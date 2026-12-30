import AVFoundation
import SwiftUI

/// Schedule bounded PCM buffers on one continuous sample timeline. Session
/// changes and sample conversion are serialized off the UI and microphone queues.
final class HistoryPlaybackSession: @unchecked Sendable {
    private static let route = DispatchQueue(label: "ClassroomASR.playbackSession", qos: .default)
    private var engine: AVAudioEngine?
    private var player: AVAudioPlayerNode?
    private var pitch: AVAudioUnitTimePitch?
    private var active = false
    private var closed = false
    private var rate: Float = 1
    private var anchor = 0
    private var lastFinished = 0
    private var scheduled = 0

    static func beforeCapture() { route.sync {} }

    private func connect(format: AVAudioFormat) throws {
        let session = AVAudioSession.sharedInstance()
        try session.setCategory(.playback, mode: .spokenAudio)
        try session.setActive(true)
        active = true
        let graph = AVAudioEngine()
        let node = AVAudioPlayerNode()
        let timePitch = AVAudioUnitTimePitch()
        timePitch.rate = rate
        graph.attach(node)
        graph.attach(timePitch)
        graph.connect(node, to: timePitch, format: format)
        graph.connect(timePitch, to: graph.mainMixerNode, format: format)
        graph.prepare()
        try graph.start()
        engine = graph
        player = node
        pitch = timePitch
    }

    func setSpeed(_ value: Float) {
        Self.route.async {
            self.rate = value
            self.pitch?.rate = value
        }
    }

    func append(_ data: Data, start: Int, end: Int,
                played: @escaping @Sendable () -> Void) async throws {
        try await withCheckedThrowingContinuation { (completion: CheckedContinuation<Void, Error>) in
            Self.route.async { [self] in
                do {
                    guard !self.closed else { throw CancellationError() }
                    guard let format = AVAudioFormat(standardFormatWithSampleRate: Double(HistoryTime.rate), channels: 1),
                          end > start, data.count == 44 + 2 * (end - start),
                          let pcm = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(end - start)),
                          let samples = pcm.floatChannelData?[0] else { throw HistoryFailure.audio }
                    pcm.frameLength = pcm.frameCapacity
                    data.withUnsafeBytes { (raw: UnsafeRawBufferPointer) in
                        for i in 0..<(end - start) {
                            let sample = raw.loadUnaligned(fromByteOffset: 44 + 2 * i, as: Int16.self)
                            samples[i] = Float(Int16(littleEndian: sample)) / 32768
                        }
                    }
                    if self.engine == nil { try self.connect(format: format) }
                    guard let node = self.player, self.engine?.isRunning == true else { throw HistoryFailure.audio }
                    if self.scheduled == 0 {
                        // Reset only after a network starvation. Never count
                        // empty hardware render time as heard speech.
                        self.anchor = start
                        self.lastFinished = start
                    }
                    self.scheduled += 1
                    node.scheduleBuffer(pcm, completionCallbackType: .dataPlayedBack) { [weak self] _ in
                        guard let self else { return }
                        Self.route.async {
                            guard !self.closed else { return }
                            self.scheduled -= 1
                            self.lastFinished = max(self.lastFinished, end)
                            if self.scheduled == 0 { self.player?.stop() }
                            played()
                        }
                    }
                    if !node.isPlaying { node.play() }
                    completion.resume()
                } catch { completion.resume(throwing: error) }
            }
        }
    }

    func position() async -> Int? {
        await withCheckedContinuation { result in
            Self.route.async {
                guard !self.closed, let node = self.player, self.engine?.isRunning == true else {
                    result.resume(returning: nil)
                    return
                }
                var current = self.lastFinished
                if self.scheduled > 0, let time = node.lastRenderTime,
                   let local = node.playerTime(forNodeTime: time), local.isSampleTimeValid {
                    current = max(current, self.anchor + Int(local.sampleTime))
                }
                result.resume(returning: current)
            }
        }
    }

    func close() {
        Self.route.async {
            self.closed = true
            self.player?.stop()
            self.engine?.stop()
            self.player = nil
            self.pitch = nil
            self.engine = nil
            if self.active {
                try? AVAudioSession.sharedInstance().setActive(false, options: .notifyOthersOnDeactivation)
                self.active = false
            }
        }
    }
}

@MainActor
final class HistoryPlayer: ObservableObject {
    @Published private(set) var sample = 0
    @Published private(set) var playing = false
    @Published private(set) var waiting = false
    @Published private(set) var speed: Float = 1
    @Published var problem: String?

    private let client: HistoryClient
    private var route: HistoryPlaybackSession?
    private var downloading: Task<Void, Never>?
    private var clock: Task<Void, Never>?
    private var queuedThrough = 0
    private var queuedCount = 0

    init(settings: ServerSettings) { client = HistoryClient(settings: settings) }

    func toggle(_ item: HistoryItem) {
        if playing { stop() }
        else { play(item, from: sample >= item.audio_samples ? 0 : sample) }
    }

    func seek(_ item: HistoryItem, to target: Int) {
        if playing { play(item, from: target) }
        else { sample = max(0, min(item.audio_samples, target)) }
    }

    func setSpeed(_ value: Float) {
        speed = value
        route?.setSpeed(value)
    }

    func play(_ item: HistoryItem, from target: Int) {
        stop()
        problem = nil
        sample = max(0, min(target, item.audio_samples))
        guard sample < item.audio_samples else { return }
        let output = HistoryPlaybackSession()
        route = output
        output.setSpeed(speed)
        playing = true
        waiting = true
        queuedThrough = sample
        fill(item, output, initial: true)
        clock = Task { [weak self] in
            while !Task.isCancelled {
                do { try await Task.sleep(nanoseconds: 200_000_000) } catch { return }
                guard let self, self.route === output else { return }
                if self.queuedCount > 0 {
                    let position = await output.position()
                    guard self.route === output else { return }
                    if let current = position {
                        self.sample = min(self.queuedThrough, max(self.sample, current))
                    } else if !self.waiting {
                        self.stop()
                        self.problem = "播放中断，请重试。"
                        return
                    }
                }
            }
        }
    }

    private func fill(_ item: HistoryItem, _ output: HistoryPlaybackSession, initial: Bool = false) {
        let start = queuedThrough
        guard start < item.audio_samples, queuedCount < 2, downloading == nil, route === output else { return }
        let count = min((initial ? 5 : 18) * HistoryTime.rate, item.audio_samples - start)
        let end = start + count
        downloading = Task { [weak self, client, output] in
            do {
                let data = try await client.audio(item, from: start, count: count)
                guard let self, self.route === output, !Task.isCancelled else { return }
                self.queuedThrough = end
                self.queuedCount += 1
                try await output.append(data, start: start, end: end) { [weak self, weak output] in
                    Task { @MainActor [weak self, weak output] in
                        guard let self, let output, self.route === output else { return }
                        self.sample = max(self.sample, end)
                        self.queuedCount -= 1
                        if end >= item.audio_samples { self.stop(); return }
                        self.waiting = self.queuedCount == 0
                        self.fill(item, output)
                    }
                }
                guard self.route === output, !Task.isCancelled else { return }
                self.downloading = nil
                self.waiting = false
                self.fill(item, output)
            } catch {
                guard let self, self.route === output, !Task.isCancelled else { return }
                self.stop()
                self.problem = (error as? HistoryFailure)?.localizedDescription ?? "无法回听这段录音，请稍后重试。"
            }
        }
    }

    func stop() {
        downloading?.cancel()
        downloading = nil
        clock?.cancel()
        clock = nil
        route?.close()
        route = nil
        queuedCount = 0
        playing = false
        waiting = false
    }

    func close() {
        stop()
        Task { [client] in await client.close() }
    }
}

struct HistoryPlaybackBar: View {
    @ObservedObject var player: HistoryPlayer
    let item: HistoryItem
    @State private var scrub: Double?

    var body: some View {
        VStack(spacing: 6) {
            HStack(spacing: 8) {
                Text(HistoryTime.clock(Int(scrub ?? Double(player.sample))))
                Slider(value: Binding(get: { scrub ?? Double(player.sample) }, set: { scrub = $0 }),
                       in: 0...Double(max(1, item.audio_samples))) { dragging in
                    if !dragging, let to = scrub {
                        scrub = nil
                        player.seek(item, to: Int(to))
                    }
                }.accessibilityLabel("回听进度")
                    .accessibilityValue(HistoryTime.clock(Int(scrub ?? Double(player.sample))))
                Text(HistoryTime.clock(item.audio_samples))
            }.font(.caption.monospacedDigit()).foregroundStyle(.secondary)
            HStack(spacing: 0) {
                Menu {
                    ForEach([0.75, 1, 1.25, 1.5, 1.75, 2] as [Float], id: \.self) { value in
                        Button { player.setSpeed(value) } label: {
                            if value == player.speed {
                                Label("\(String(format: "%g", value))×", systemImage: "checkmark")
                            } else { Text("\(String(format: "%g", value))×") }
                        }
                    }
                } label: {
                    Text("\(String(format: "%g", player.speed))×").font(.callout.monospacedDigit().weight(.medium))
                        .frame(width: 54, height: 44)
                }.accessibilityLabel("播放倍速")
                Spacer()
                Button { player.seek(item, to: player.sample - 160_000) } label: {
                    Image(systemName: "gobackward.10").frame(width: 48, height: 44)
                }.accessibilityLabel("后退十秒")
                Spacer()
                Button { player.toggle(item) } label: {
                    ZStack {
                        Circle().fill(Color.classroom).frame(width: 52, height: 52)
                        if player.waiting { ProgressView().tint(.white) }
                        else {
                            Image(systemName: player.playing ? "pause.fill" : "play.fill")
                                .font(.title3).foregroundStyle(.white)
                        }
                    }
                }.accessibilityLabel(player.playing ? "暂停回听" : "播放原声")
                Spacer()
                Button { player.seek(item, to: player.sample + 160_000) } label: {
                    Image(systemName: "goforward.10").frame(width: 48, height: 44)
                }.accessibilityLabel("前进十秒")
                Spacer()
                Button { player.seek(item, to: 0) } label: {
                    Image(systemName: "backward.end.fill").font(.body).frame(width: 54, height: 44)
                }.accessibilityLabel("回到开头")
            }.font(.title2).buttonStyle(.plain).foregroundStyle(Color.classroom)
        }
        .padding(.horizontal, 20).padding(.top, 4).padding(.bottom, 10)
        .background(.regularMaterial)
    }
}
