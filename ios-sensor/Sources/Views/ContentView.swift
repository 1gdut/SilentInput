import SwiftUI
import VisionKit

struct ContentView: View {
    @Environment(\.scenePhase) private var scene
    @StateObject private var camera = TrueDepthManager()
    @StateObject private var output = CaptureOutput()
    @StateObject private var link = CalibrationLink()
    @State private var scanning = false
    @State private var scanError = false
    @AppStorage("macAddress") private var address = ""
    @State private var pin = ""
    @State private var confirmDelete = false
    @FocusState private var editing: Bool

    private var preview: SensorPreview { camera.preview }
    private var linked: Bool { link.state != .idle }
    private var active: Bool { output.state != .idle || linked }

    var body: some View {
        NavigationStack {
            ScrollView {
                VStack(alignment: .leading, spacing: 22) {
                    if output.state == .idle { calibration }
                    monitor
                    if let failure = camera.failure { warning(failure) }
                    if let error = output.error { warning(error) }
                    if !linked && (active || !output.status.isEmpty) {
                        HStack {
                            if output.state == .pairing { ProgressView() }
                            Text(output.state == .pairing ? "正在等待 Mac 配对…" : output.status)
                                .font(.subheadline.monospacedDigit())
                        }
                        .foregroundStyle(active ? Color.mint : Color.secondary)
                    }
                    if !linked && output.state != .saving {
                        if output.state == .idle {
                            DisclosureGroup("普通输入与手动配对") { network }
                        } else { network }
                    }
                    if output.state == .saving || !active { local }
                }
                .padding()
            }
            .scrollDismissesKeyboard(.immediately)
            .background(Color(uiColor: .systemGroupedBackground))
            .navigationTitle("无声采集")
            .navigationBarTitleDisplayMode(.inline)
            .toolbar {
                ToolbarItem(placement: .topBarTrailing) {
                    Label("不录音", systemImage: "mic.slash")
                        .labelStyle(.titleAndIcon).font(.caption).foregroundStyle(.secondary)
                }
                ToolbarItemGroup(placement: .keyboard) {
                    Spacer()
                    Button("完成") { editing = false }
                }
            }
        }
        .preferredColorScheme(.dark)
        .tint(.mint)
        .onAppear {
            let destination = output
            let live = link
            camera.onPacket = { [weak destination, weak live] frame in
                destination?.accept(frame)
                live?.accept(frame)
            }
            camera.onStop = { [weak destination, weak live] in
                if live?.state != .idle { live?.disconnect() }
                destination?.stop(reason: "相机停止，本次采集中断。")
            }
        }
        .onChange(of: scene) { _, phase in
            if phase == .background { camera.stop() }
        }
        .onChange(of: address) { _, _ in pin = "" }
        .onDisappear { camera.stop() }
        // A cold launch starts inactive. Restart on the actual foreground
        // transition instead of holding on to the initial environment value.
        .task(id: scene) {
            guard scene == .active else { return }
            while !Task.isCancelled {
                if !active && !scanning { link.checkInbox() }
                try? await Task.sleep(for: .seconds(1))
            }
        }
        .sheet(isPresented: $scanning) {
            NavigationStack {
                InviteScanner { ticket in
                    link.offer(ticket)
                    scanning = false
                } failed: {
                    scanning = false
                    scanError = true
                }
                .navigationTitle("扫描 Mac 上的连接码")
                .navigationBarTitleDisplayMode(.inline)
                .toolbar {
                    ToolbarItem(placement: .cancellationAction) {
                        Button("取消") { scanning = false }
                    }
                }
            }
        }
        .alert("无法启动扫码", isPresented: $scanError) {
            Button("知道了", role: .cancel) { }
        } message: { Text("请允许相机权限，或在 Mac 上用直连。") }
    }

    private var calibration: some View {
        VStack(alignment: .leading, spacing: 12) {
            Label(link.invite?.dictation == true ? "无声输入" : link.invite == nil ? "连接 Mac" : "个人校准",
                  systemImage: "macbook.and.iphone").font(.headline)
            if !link.message.isEmpty {
                Text(link.message).foregroundStyle(linked ? Color.mint : Color.orange)
                    .font(.body.monospacedDigit())
            }
            if linked {
                HStack {
                    if link.state == .recording {
                        Button(link.invite?.dictation == true ? "结束输入" : "结束本句") {
                            link.finish()
                        }.buttonStyle(.borderedProminent)
                    }
                    Button("断开并关闭相机") {
                        link.disconnect()
                        camera.stop()
                    }.buttonStyle(.bordered)
                }
            } else {
                if let invite = link.invite {
                    Text("来自 Mac  ·  " + (invite.url.host ?? "")).font(.subheadline)
                    Text(invite.dictation
                         ? "允许这台 Mac 控制开始与结束。输入时发送口型、下半脸、深度和网格，待机不传画面。请在 Mac 核对保存开关。仅限可信 Wi-Fi，传输未加密。"
                         : "仅连接你刚启动的 Mac。允许它在本页打开时控制录句并保存画面、网格和深度。等待时不发送画面。仅限可信 Wi-Fi，传输未加密。")
                        .font(.footnote).foregroundStyle(.secondary)
                    Button {
                        editing = false
                        camera.start()
                        if camera.running { link.connect() }
                    } label: {
                        Label("连接并开启预览", systemImage: "video").frame(maxWidth: .infinity)
                    }.buttonStyle(.borderedProminent).controlSize(.large).foregroundStyle(.black)
                    Button("忽略邀请") { link.disconnect() }.font(.footnote)
                } else {
                    Text("先在 Mac 启动无声输入或个人校准。扫码连接一次，之后在 Mac 上控制每段输入。")
                        .font(.subheadline).foregroundStyle(.secondary)
                }
                Button {
                    editing = false
                    guard DataScannerViewController.isSupported && DataScannerViewController.isAvailable
                    else { scanError = true; return }
                    if camera.running { camera.stop() }
                    scanning = true
                } label: {
                    Label("扫码连接 Mac", systemImage: "qrcode.viewfinder").frame(maxWidth: .infinity)
                }.buttonStyle(.bordered)
            }
        }
        .padding()
        .background(Color(uiColor: .secondarySystemGroupedBackground), in: .rect(cornerRadius: 20))
    }

    private var monitor: some View {
        VStack(spacing: 16) {
            HStack {
                Circle().fill(preview.tracked ? .mint : camera.running ? .orange : .gray)
                    .frame(width: 8, height: 8)
                Text(preview.detail).font(.subheadline)
                Spacer()
            }
            HStack(alignment: .top, spacing: 8) {
                tile("口型", "mouth", preview.mouth)
                tile("下半脸", "face.dashed", preview.lower)
                tile("深度", "square.3.layers.3d", preview.depth)
            }
            if camera.running {
                Divider()
                HStack {
                    metric("画面帧率", String(format: "%.1f", preview.fps))
                    metric("深度帧率", String(format: "%.1f", preview.depthFPS))
                    metric("深度有效", preview.validDepth.map { String(format: "%.0f%%", $0 * 100) } ?? "–")
                }
                HStack {
                    metric("帧差 ms", preview.skewMS.map { String(format: "%.1f", $0) } ?? "–")
                    metric("网格点", "\(preview.meshCount)")
                    metric("失跟 / 估丢", "\(preview.trackingLoss) / \(preview.estimatedDrops)")
                }
            }
            Button {
                editing = false
                if camera.running { camera.stop() } else { camera.start() }
            } label: {
                Label(camera.running ? "关闭相机" : "开始预览",
                      systemImage: camera.running ? "video.slash" : "video")
                    .frame(maxWidth: .infinity)
            }
            .buttonStyle(.borderedProminent)
            .tint(camera.running ? .gray.opacity(0.35) : .mint)
            .foregroundStyle(camera.running ? .white : .black)
            .controlSize(.large)
            .disabled(active)
        }
        .padding()
        .background(Color(uiColor: .secondarySystemGroupedBackground), in: .rect(cornerRadius: 20))
    }

    private var network: some View {
        VStack(alignment: .leading, spacing: 12) {
            Label("发送到 Mac", systemImage: "laptopcomputer").font(.headline)
            if !active {
                HStack {
                    TextField("192.168.1.8:8765", text: $address)
                        .keyboardType(.numbersAndPunctuation)
                        .accessibilityLabel("Mac 局域网地址")
                    SecureField("配对码", text: $pin)
                        .keyboardType(.numberPad)
                        .frame(width: 100)
                }
                .focused($editing)
                .textFieldStyle(.roundedBorder)
                .textInputAutocapitalization(.never)
                .autocorrectionDisabled()
                Text("仅限可信 Wi-Fi。配对后明文发送口型、下半脸、深度和网格。")
                    .font(.footnote).foregroundStyle(.secondary)
                Button("连接并等待 Mac 快捷键") {
                    guard let ticket = CalibrationInvite(address: address, pin: pin) else { return }
                    editing = false
                    link.offer(ticket)
                    pin = ""
                }
                .buttonStyle(.borderedProminent)
                .controlSize(.large)
                .disabled(CalibrationInvite(address: address, pin: pin) == nil)
            }
            Button {
                editing = false
                if active { output.stop() }
                else { output.connect(address: address, pin: pin) }
            } label: {
                let stopping = output.state == .streaming
                let title = output.state == .finishing ? "正在结束…" :
                    stopping ? "停止发送" : active ? "取消配对" : "旧版单句发送"
                Label(title, systemImage: active ? "stop.fill" : "arrow.up.circle")
                    .frame(maxWidth: .infinity)
            }
            .buttonStyle(.borderedProminent)
            .controlSize(.large)
            .tint(active ? .orange : .mint)
            .foregroundStyle(.black)
            .disabled(!camera.running || output.state == .finishing)
        }
    }

    private var local: some View {
        VStack(alignment: .leading, spacing: 12) {
            Divider()
            Label("本机样本", systemImage: "iphone").font(.headline)
            if let take = output.take {
                HStack {
                    ShareLink(item: take) {
                        Label("导出样本", systemImage: "square.and.arrow.up")
                    }
                    Spacer()
                    Button("删除", role: .destructive) { confirmDelete = true }
                }
                .buttonStyle(.bordered)
                .confirmationDialog("删除手机上的样本？", isPresented: $confirmDelete, titleVisibility: .visible) {
                    Button("删除样本", role: .destructive) { output.deleteTake() }
                }
                Text("包含面部数据。请导出到自己的 Mac，删除后可重新录制。")
                    .font(.footnote).foregroundStyle(.secondary)
            } else {
                let saving = output.state == .saving
                Button {
                    editing = false
                    if saving { output.stop() } else { output.record() }
                } label: {
                    Label(saving ? "停止录制" : "仅录到本机", systemImage: saving ? "stop.fill" : "record.circle")
                        .frame(maxWidth: .infinity)
                }
                .buttonStyle(.bordered)
                .controlSize(.large)
                .tint(saving ? .orange : .mint)
                .disabled(!camera.running)
                Text("最长 15 秒，约 90 MB。样本留在手机，直到手动删除。")
                    .font(.footnote).foregroundStyle(.secondary)
            }
        }
    }

    private func metric(_ label: String, _ value: String) -> some View {
        VStack(spacing: 3) {
            Text(value).font(.headline.monospacedDigit()).lineLimit(1).minimumScaleFactor(0.65)
            Text(label).font(.caption).foregroundStyle(.secondary)
        }
        .frame(maxWidth: .infinity)
    }

    private func tile(_ label: String, _ icon: String, _ image: UIImage?) -> some View {
        VStack(spacing: 6) {
            Color.black.aspectRatio(1, contentMode: .fit)
                .overlay {
                    if let image { Image(uiImage: image).resizable() }
                    else { Image(systemName: icon).font(.title2).foregroundStyle(.secondary) }
                }
                .clipShape(.rect(cornerRadius: 12))
            Text(label).font(.caption).foregroundStyle(.secondary)
        }
    }

    private func warning(_ message: String) -> some View {
        Label(message, systemImage: "exclamationmark.triangle")
            .foregroundStyle(.orange).font(.subheadline)
    }
}
