use ir::{
    EngineConfig, EngineError, FillRule, FillStyle, PathSegment, Point, Primitive, RasterImage,
    Rgba8, Shape, VectorDocument, VectorizerEngine,
};
use vtracer::ir::PathCmd;
use vtracer::{ColorImage, Config, FitMode, Hierarchical, Preset};

pub struct VTracerEngine {
    pub cutout: bool,
}

impl VectorizerEngine for VTracerEngine {
    fn name(&self) -> &'static str {
        if self.cutout {
            "vtracer_cutout"
        } else {
            "vtracer_stacked"
        }
    }

    fn vectorize(
        &self,
        image: &RasterImage,
        config: &EngineConfig,
    ) -> Result<VectorDocument, EngineError> {
        let mut vt_cfg = match config.profile.as_str() {
            "bw" => Config::from_preset(Preset::Bw),
            "photo" => Config::from_preset(Preset::Photo),
            "pixel" => {
                let mut c = Config::from_preset(Preset::Poster);
                c.mode = FitMode::Pixel;
                c
            }
            _ => Config::from_preset(Preset::Poster),
        };

        vt_cfg.hierarchical = if self.cutout || config.cutout {
            Hierarchical::Cutout
        } else {
            Hierarchical::Stacked
        };
        vt_cfg.filter_speckle = config.filter_speckle;
        // Map smoothness [0.0..1.0] to corner threshold degrees [25..115]
        let smoothness = config.smoothness.clamp(0.0, 1.0);
        vt_cfg.corner_threshold = (25.0 + smoothness * 90.0).round() as i32;
        if let Some(mc) = config.max_colors {
            vt_cfg.max_colors = Some(mc.clamp(2, 256));
        }

        let pipeline = vt_cfg
            .build()
            .map_err(|e| EngineError::Processing(format!("vtracer config build error: {e}")))?;

        let color_img = ColorImage {
            pixels: image.rgba.clone(),
            width: image.width as usize,
            height: image.height as usize,
        };

        let vdoc = pipeline
            .run(&color_img)
            .map_err(|e| EngineError::Processing(format!("vtracer run error: {e}")))?;

        let mut doc = VectorDocument::new(vdoc.width as f64, vdoc.height as f64);
        for (idx, vshape) in vdoc.shapes.into_iter().enumerate() {
            let c = vshape.paint.color();
            let color = Rgba8::new(c.r, c.g, c.b, c.a);

            let mut segments = Vec::new();
            for sp in vshape.path.subpaths {
                for cmd in sp.commands {
                    match cmd {
                        PathCmd::MoveTo(p) => {
                            segments.push(PathSegment::MoveTo {
                                to: Point::new(p.x, p.y),
                            });
                        }
                        PathCmd::LineTo(p) => {
                            segments.push(PathSegment::LineTo {
                                to: Point::new(p.x, p.y),
                            });
                        }
                        PathCmd::CubicTo(c1, c2, to) => {
                            segments.push(PathSegment::CubicTo {
                                ctrl1: Point::new(c1.x, c1.y),
                                ctrl2: Point::new(c2.x, c2.y),
                                to: Point::new(to.x, to.y),
                            });
                        }
                        PathCmd::Close => {
                            segments.push(PathSegment::Close);
                        }
                    }
                }
            }

            if !segments.is_empty() {
                doc.shapes.push(Shape {
                    id: Some(format!("vt_{idx}")),
                    primitive: Primitive::Path { segments },
                    fill: Some(FillStyle::Solid(color)),
                    fill_rule: FillRule::NonZero,
                    stroke: None,
                });
            }
        }

        Ok(doc)
    }
}
