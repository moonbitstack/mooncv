///|
fn main {
  try {
    // 1. Create synthetic 16x16 grayscale image with bright document quad
    let img = @core.Mat::zeros(16, 16, channels=1)
    for y = 3; y <= 12; y = y + 1 {
      for x = 3; x <= 12; x = x + 1 {
        img.set(y, x, 220.0)
      }
    }
    let edges = @mooncv.canny(img, 50.0, 150.0)
    let (_, bin) = @mooncv.threshold(img, 0.0, kind=@imgproc.Otsu)
    let contours = @mooncv.find_contours(bin)
    let rect = @mooncv.rectify_document(
      img,
      [
        { x: 3.0, y: 3.0, },
        { x: 12.0, y: 3.0, },
        { x: 12.0, y: 12.0, },
        { x: 3.0, y: 12.0, },
      ],
      8,
      8,
    )
    let (kps, descs) = @mooncv.orb_detect_and_compute(
      img,
      max_features=20,
      fast_thresh=10.0,
    )
    println(
      "01-document-rectify OK: contours=\{contours.length()}, edges_center=\{edges.at(3, 8)}, rect_center=\{rect.at(4, 4)}, orb=\{kps.length()}/\{descs.length()}",
    )
  } catch {
    _ => abort("01-document-rectify failed")
  }
}
