use anyhow::{anyhow, Context, Result};
use image::{codecs::jpeg::JpegEncoder, DynamicImage, ImageBuffer, Rgba};
use ir::RasterImage;
use resvg::{tiny_skia, usvg};
use std::fs::File;
use std::io::BufWriter;
use std::path::Path;

/// Renders an SVG string into a straight RGBA8 `RasterImage` composited onto `matte` at `(target_w, target_h)`.
/// If `target_w` or `target_h` is 0, uses the SVG's own intrinsic integer dimensions.
pub fn render_svg_to_rgba(
    svg: &str,
    target_w: u32,
    target_h: u32,
    matte: [u8; 3],
) -> Result<RasterImage> {
    let opt = usvg::Options::default();
    let tree = usvg::Tree::from_str(svg, &opt)
        .map_err(|e| anyhow!("usvg failed to parse SVG: {e}"))?;

    let intrinsic = tree.size();
    let iw = intrinsic.width().max(1.0);
    let ih = intrinsic.height().max(1.0);

    let (w, h) = if target_w == 0 || target_h == 0 {
        let int_sz = intrinsic.to_int_size();
        (int_sz.width().max(1), int_sz.height().max(1))
    } else {
        (target_w, target_h)
    };

    let mut pixmap = tiny_skia::Pixmap::new(w, h)
        .ok_or_else(|| anyhow!("failed to allocate {w}x{h} tiny_skia pixmap"))?;
    pixmap.fill(tiny_skia::Color::from_rgba8(matte[0], matte[1], matte[2], 255));

    let sx = w as f32 / iw;
    let sy = h as f32 / ih;
    let scale = sx.min(sy);
    let tx = (w as f32 - iw * scale) * 0.5;
    let ty = (h as f32 - ih * scale) * 0.5;
    let transform = tiny_skia::Transform::from_scale(scale, scale).post_translate(tx, ty);

    resvg::render(&tree, transform, &mut pixmap.as_mut());

    // Background was opaque (alpha=255), so premultiplied RGBA equals straight RGBA.
    let data = pixmap.take();
    Ok(RasterImage::new_rgba(w, h, data)?)
}

/// Loads any PNG/JPEG/WEBP raster image and composites transparent pixels onto `matte`.
pub fn load_raster(path: &Path, matte: [u8; 3]) -> Result<RasterImage> {
    let dyn_img = image::open(path)
        .with_context(|| format!("failed to open raster image {}", path.display()))?;
    let rgba_img = dyn_img.to_rgba8();
    let (w, h) = rgba_img.dimensions();
    let mut out = Vec::with_capacity((w as usize) * (h as usize) * 4);
    for px in rgba_img.pixels() {
        let a = px[3] as f32 / 255.0;
        let inv = 1.0 - a;
        let r = (px[0] as f32 * a + matte[0] as f32 * inv)
            .round()
            .clamp(0.0, 255.0) as u8;
        let g = (px[1] as f32 * a + matte[1] as f32 * inv)
            .round()
            .clamp(0.0, 255.0) as u8;
        let b = (px[2] as f32 * a + matte[2] as f32 * inv)
            .round()
            .clamp(0.0, 255.0) as u8;
        out.extend_from_slice(&[r, g, b, 255]);
    }
    Ok(RasterImage::new_rgba(w, h, out)?)
}

pub fn save_png(img: &RasterImage, path: &Path) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let buf: ImageBuffer<Rgba<u8>, Vec<u8>> =
        ImageBuffer::from_raw(img.width, img.height, img.rgba.clone())
            .ok_or_else(|| anyhow!("invalid buffer size when saving PNG {}", path.display()))?;
    buf.save(path)
        .with_context(|| format!("failed to save PNG {}", path.display()))?;
    Ok(())
}

pub fn save_jpeg(img: &RasterImage, path: &Path, quality: u8) -> Result<()> {
    if let Some(parent) = path.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let buf: ImageBuffer<Rgba<u8>, Vec<u8>> =
        ImageBuffer::from_raw(img.width, img.height, img.rgba.clone())
            .ok_or_else(|| anyhow!("invalid buffer size when saving JPEG {}", path.display()))?;
    let rgb = DynamicImage::ImageRgba8(buf).to_rgb8();
    let file = File::create(path)
        .with_context(|| format!("failed to create JPEG {}", path.display()))?;
    let mut writer = BufWriter::new(file);
    let mut encoder = JpegEncoder::new_with_quality(&mut writer, quality);
    encoder.encode_image(&rgb)?;
    Ok(())
}

/// Downscales by `factor` using triangle filtering and upscales back to original size, then applies JPEG compression.
pub fn degrade_downscale_jpeg(
    img: &RasterImage,
    downscale_factor: u32,
    jpeg_path: &Path,
    quality: u8,
) -> Result<RasterImage> {
    let buf: ImageBuffer<Rgba<u8>, Vec<u8>> =
        ImageBuffer::from_raw(img.width, img.height, img.rgba.clone())
            .ok_or_else(|| anyhow!("invalid buffer for degradation"))?;
    let dyn_img = DynamicImage::ImageRgba8(buf);
    let sw = (img.width / downscale_factor.max(1)).max(8);
    let sh = (img.height / downscale_factor.max(1)).max(8);
    let small = dyn_img.resize_exact(sw, sh, image::imageops::FilterType::Triangle);
    let restored = small.resize_exact(img.width, img.height, image::imageops::FilterType::Triangle);
    let restored_rgba = RasterImage::new_rgba(img.width, img.height, restored.to_rgba8().into_raw())?;
    save_jpeg(&restored_rgba, jpeg_path, quality)?;
    load_raster(jpeg_path, [255, 255, 255])
}

/// Upscales a small crisp pixel-art raster using nearest-neighbor sampling.
pub fn upscale_nearest(img: &RasterImage, factor: u32) -> Result<RasterImage> {
    let f = factor.max(1);
    let buf: ImageBuffer<Rgba<u8>, Vec<u8>> =
        ImageBuffer::from_raw(img.width, img.height, img.rgba.clone())
            .ok_or_else(|| anyhow!("invalid buffer for nearest upscale"))?;
    let dyn_img = DynamicImage::ImageRgba8(buf);
    let big = dyn_img.resize_exact(
        img.width * f,
        img.height * f,
        image::imageops::FilterType::Nearest,
    );
    Ok(RasterImage::new_rgba(
        img.width * f,
        img.height * f,
        big.to_rgba8().into_raw(),
    )?)
}
