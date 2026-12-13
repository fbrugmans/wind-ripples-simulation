// 13 dec. 2026: zet een reeks PNG-beelden om in een H.264-MP4 (AVFoundation van macOS; geen ffmpeg nodig).
// Gebruik: swift figuren/png_naar_mp4.swift <map met 000.png, 001.png, ...> <duren.txt: één duur in ms per regel> <uit.mp4> [fps]
// Vaste beeldfrequentie (standaard 20 beelden/s): elk beeld wordt herhaald tot zijn duur vol is (duren moeten veelvouden van 1000/fps zijn).
import AVFoundation
import ImageIO

let arg = CommandLine.arguments
guard arg.count >= 4 else { print("gebruik: png_naar_mp4.swift map duren.txt uit.mp4 [fps]"); exit(1) }
let map = arg[1], uit = URL(fileURLWithPath: arg[3]); let fps = arg.count > 4 ? Int32(arg[4])! : 20
let duren = try! String(contentsOfFile: arg[2], encoding: .utf8).split(separator: "\n").map { Int($0.trimmingCharacters(in: .whitespaces))! }
let bestanden = (0..<duren.count).map { String(format: "%@/%03d.png", map, $0) }

func cgBeeld(_ pad: String) -> CGImage {
    let bron = CGImageSourceCreateWithURL(URL(fileURLWithPath: pad) as CFURL, nil)!   // pixels, los van de dpi in het bestand
    return CGImageSourceCreateImageAtIndex(bron, 0, nil)!
}
let eerste = cgBeeld(bestanden[0]); let B = eerste.width & ~1, H = eerste.height & ~1   // even maten voor H.264

try? FileManager.default.removeItem(at: uit)
let schrijver = try! AVAssetWriter(outputURL: uit, fileType: .mp4)
let inst: [String: Any] = [AVVideoCodecKey: AVVideoCodecType.h264, AVVideoWidthKey: B, AVVideoHeightKey: H,
    AVVideoCompressionPropertiesKey: [AVVideoAverageBitRateKey: 4_000_000, AVVideoProfileLevelKey: AVVideoProfileLevelH264HighAutoLevel,
                                      AVVideoMaxKeyFrameIntervalKey: Int(fps) * 2]]
let invoer = AVAssetWriterInput(mediaType: .video, outputSettings: inst); invoer.expectsMediaDataInRealTime = false
let adapter = AVAssetWriterInputPixelBufferAdaptor(assetWriterInput: invoer, sourcePixelBufferAttributes:
    [kCVPixelBufferPixelFormatTypeKey as String: kCVPixelFormatType_32ARGB, kCVPixelBufferWidthKey as String: B, kCVPixelBufferHeightKey as String: H])
schrijver.add(invoer); schrijver.startWriting(); schrijver.startSession(atSourceTime: .zero)

func buffer(_ cg: CGImage) -> CVPixelBuffer {
    var pb: CVPixelBuffer?; CVPixelBufferCreate(kCFAllocatorDefault, B, H, kCVPixelFormatType_32ARGB, nil, &pb)
    CVPixelBufferLockBaseAddress(pb!, [])
    let ctx = CGContext(data: CVPixelBufferGetBaseAddress(pb!), width: B, height: H, bitsPerComponent: 8, bytesPerRow: CVPixelBufferGetBytesPerRow(pb!),
                        space: CGColorSpaceCreateDeviceRGB(), bitmapInfo: CGImageAlphaInfo.noneSkipFirst.rawValue)!
    ctx.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1)); ctx.fill(CGRect(x: 0, y: 0, width: B, height: H))
    ctx.draw(cg, in: CGRect(x: 0, y: H - cg.height, width: cg.width, height: cg.height))   // bovenkant bewaren bij afsnijden van één pixel
    CVPixelBufferUnlockBaseAddress(pb!, []); return pb!
}

let msPerBeeld = 1000 / Int(fps); var n: Int64 = 0
for (i, pad) in bestanden.enumerated() {
    precondition(duren[i] % msPerBeeld == 0, "duur \(duren[i]) ms is geen veelvoud van \(msPerBeeld) ms")
    let pb = buffer(i == 0 ? eerste : cgBeeld(pad))
    for _ in 0..<(duren[i] / msPerBeeld) {
        while !invoer.isReadyForMoreMediaData { usleep(2000) }
        adapter.append(pb, withPresentationTime: CMTime(value: n, timescale: fps)); n += 1
    }
}
invoer.markAsFinished()
let klaar = DispatchSemaphore(value: 0); schrijver.finishWriting { klaar.signal() }; klaar.wait()
if schrijver.status != .completed { print("mislukt:", schrijver.error as Any); exit(2) }
print("geschreven", uit.path, "\(B)x\(H)", n, "beelden,", Double(n) / Double(fps), "s")
