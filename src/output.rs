use crate::sim::RunArtifact;
use anyhow::{Context, Result};
use std::fs;
use std::path::Path;

pub fn write_outputs(dir: impl AsRef<Path>, runs: &[RunArtifact]) -> Result<()> {
    fs::create_dir_all(dir.as_ref())
        .with_context(|| format!("create output dir {}", dir.as_ref().display()))?;
    let mut timeseries = csv::Writer::from_path(dir.as_ref().join("memory_timeseries.csv"))?;
    for run in runs {
        for tick in &run.ticks {
            timeseries.serialize(tick)?;
        }
    }
    timeseries.flush()?;

    let mut summary = csv::Writer::from_path(dir.as_ref().join("summary.csv"))?;
    for run in runs {
        summary.serialize(&run.summary)?;
    }
    summary.flush()?;
    Ok(())
}
