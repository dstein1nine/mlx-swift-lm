// DecodeRewarm.swift — after a prefill, read decode's most-used experts back into the
// page cache, so decode does not fetch them one miss at a time from disk.

import Foundation

/// A prefill reads every expert once, which pushes decode's hot experts out of the page
/// cache. This counts which experts decode routes to, and when decode starts after a
/// prefill that read at least the budget, reads the hottest experts (up to
/// `MLX_MOE_REWARM_GB`, 0 = off) in the background, hottest first.
public final class DecodeRewarm: @unchecked Sendable {
    public static let shared = DecodeRewarm()

    public let budgetBytes: Int
    let workers: Int
    /// Decode waits for the rewarm instead of running beside it (`MLX_MOE_REWARM_SYNC=1`).
    let sync: Bool
    let chunkBytes = 4 << 20

    private let lock = NSLock()
    private var counts: [[UInt32]] = []
    private var extents: [Int: (Int) -> [UnitExtent]?] = [:]
    private var promptBytes = 0
    private var generation = 0
    private let queue = DispatchQueue(label: "mlx.moe.rewarm", qos: .utility)

    init(environment: [String: String] = ProcessInfo.processInfo.environment) {
        let gb = Double(environment["MLX_MOE_REWARM_GB"] ?? "") ?? 0
        budgetBytes = Int(gb * 1e9)
        workers = max(1, Int(environment["MLX_MOE_REWARM_QD"] ?? "") ?? 8)
        sync = environment["MLX_MOE_REWARM_SYNC"] == "1"
    }

    public var isEnabled: Bool { budgetBytes > 0 }

    /// `extents` returns one expert's file extents for layer `layer`.
    public func register(layer: Int, experts: Int, extents: @escaping (Int) -> [UnitExtent]?) {
        guard isEnabled, layer >= 0 else { return }
        lock.withLock {
            while counts.count <= layer { counts.append([]) }
            counts[layer] = [UInt32](repeating: 0, count: experts)
            self.extents[layer] = extents
        }
    }

    public func notePromptRead(bytes: Int) {
        guard isEnabled else { return }
        lock.withLock {
            promptBytes += bytes
            generation += 1  // a running rewarm stops: this prefill evicts what it read
        }
    }

    /// Experts decode routed to in `layer` this token, hits and misses alike.
    public func noteDecode(layer: Int, experts: [Int]) {
        guard isEnabled else { return }
        let start: Int? = lock.withLock {
            guard layer < counts.count else { return nil }
            for e in experts where e < counts[layer].count { counts[layer][e] &+= 1 }
            guard promptBytes >= budgetBytes else { return nil }
            promptBytes = 0
            generation += 1
            return generation
        }
        guard let start else { return }
        if sync { rewarm(generation: start) } else { queue.async { self.rewarm(generation: start) } }
    }

    /// The hottest experts' extents up to the budget, and their share of all counted uses.
    private func plan() -> ([UnitExtent], Double) {
        let (snapshot, providers) = lock.withLock { (counts, extents) }
        var ranked: [(count: UInt32, layer: Int, expert: Int)] = []
        for (layer, row) in snapshot.enumerated() {
            for (expert, n) in row.enumerated() where n > 0 { ranked.append((n, layer, expert)) }
        }
        ranked.sort { $0.count > $1.count }
        var out: [UnitExtent] = []
        var bytes = 0
        var covered: UInt64 = 0
        for r in ranked {
            guard bytes < budgetBytes, let ex = providers[r.layer]?(r.expert) else { break }
            out += ex
            bytes += ex.reduce(0) { $0 + $1.length }
            covered += UInt64(r.count)
        }
        let total = ranked.reduce(UInt64(0)) { $0 + UInt64($1.count) }
        return (out, total > 0 ? Double(covered) / Double(total) : 0)
    }

    private func rewarm(generation start: Int) {
        let t0 = DispatchTime.now().uptimeNanoseconds
        let (plan, coverage) = plan()
        guard !plan.isEmpty else { return }
        var pieces: [UnitExtent] = []
        for e in plan {
            var done = 0
            while done < e.length {
                let n = min(chunkBytes, e.length - done)
                pieces.append(UnitExtent(path: e.path, fileOffset: e.fileOffset + UInt64(done), length: n))
                done += n
            }
        }
        let chunks = pieces
        let fds = Dictionary(uniqueKeysWithValues: Set(chunks.map(\.path)).map { ($0, open($0, O_RDONLY)) })
        defer { for fd in fds.values where fd >= 0 { close(fd) } }
        let readBytes = ManagedAtomicCounter()
        let workers = min(self.workers, chunks.count)
        DispatchQueue.concurrentPerform(iterations: workers) { w in
            let buffer = UnsafeMutableRawPointer.allocate(byteCount: chunkBytes, alignment: 16384)
            defer { buffer.deallocate() }
            for i in stride(from: w, to: chunks.count, by: workers) {
                if lock.withLock({ generation != start }) { return }
                let c = chunks[i]
                guard let fd = fds[c.path], fd >= 0 else { continue }
                let n = pread(fd, buffer, c.length, off_t(c.fileOffset))
                if n > 0 { readBytes.add(n) }
            }
        }
        let s = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1e9
        let gb = Double(readBytes.value) / 1e9
        let stopped = lock.withLock { generation != start } ? " (stopped by a new prompt)" : ""
        print(String(
            format: "[rewarm] read %.1f GB of hot experts (%.0f%% of decode's uses) in %.1f s%@%@",
            gb, coverage * 100, s, sync ? " (decode waited)" : "", stopped))
    }
}

final class ManagedAtomicCounter: @unchecked Sendable {
    private let lock = NSLock()
    private var _value = 0
    func add(_ n: Int) { lock.withLock { _value += n } }
    var value: Int { lock.withLock { _value } }
}
