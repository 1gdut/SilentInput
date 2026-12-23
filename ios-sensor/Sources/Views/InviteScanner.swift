import SwiftUI
import VisionKit

/// QR recognition stays on the phone. Never open arbitrary URLs from a QR.
struct InviteScanner: UIViewControllerRepresentable {
    let found: (CalibrationInvite) -> Void
    let failed: () -> Void

    func makeUIViewController(context: Context) -> DataScannerViewController {
        let controller = DataScannerViewController(
            recognizedDataTypes: [.barcode(symbologies: [.qr])],
            qualityLevel: .balanced, recognizesMultipleItems: true,
            isHighFrameRateTrackingEnabled: false, isHighlightingEnabled: true
        )
        controller.delegate = context.coordinator
        return controller
    }

    func updateUIViewController(_ controller: DataScannerViewController, context: Context) {
        guard !controller.isScanning else { return }
        DispatchQueue.main.async {
            do { try controller.startScanning() }
            catch { failed() }
        }
    }

    static func dismantleUIViewController(_ controller: DataScannerViewController, coordinator: Coordinator) {
        controller.stopScanning()
    }

    func makeCoordinator() -> Coordinator { Coordinator(owner: self) }

    @MainActor
    final class Coordinator: NSObject, DataScannerViewControllerDelegate {
        let owner: InviteScanner
        private var done = false
        init(owner: InviteScanner) { self.owner = owner }
        func dataScanner(_ dataScanner: DataScannerViewController, didAdd addedItems: [RecognizedItem],
                         allItems: [RecognizedItem]) {
            for item in addedItems where !done {
                if case let .barcode(code) = item, let value = code.payloadStringValue,
                   let invite = CalibrationInvite(value) {
                    done = true
                    dataScanner.stopScanning()
                    owner.found(invite)
                }
            }
        }

        func dataScanner(_ dataScanner: DataScannerViewController,
                         becameUnavailableWithError error: DataScannerViewController.ScanningUnavailable) {
            owner.failed()
        }
    }
}
