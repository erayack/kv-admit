use crate::model::ByteSize;
use crate::sim::RunArtifact;
use anyhow::Result;
use plotters::prelude::*;
use std::path::Path;

pub fn write_plot(path: impl AsRef<Path>, budget: ByteSize, runs: &[RunArtifact]) -> Result<()> {
    let root = BitMapBackend::new(path.as_ref(), (1200, 800)).into_drawing_area();
    root.fill(&WHITE)?;
    let (upper, lower) = root.split_vertically(560);
    let max_tick = runs
        .iter()
        .flat_map(|r| r.ticks.iter().map(|t| t.tick))
        .max()
        .unwrap_or(1)
        .max(1);
    let max_bytes = runs
        .iter()
        .flat_map(|r| r.ticks.iter().map(|t| t.live_bytes))
        .max()
        .unwrap_or(budget)
        .max(budget)
        .max(1);
    let mut chart = ChartBuilder::on(&upper)
        .caption("KV cache memory over time", ("sans-serif", 30))
        .margin(20)
        .x_label_area_size(40)
        .y_label_area_size(70)
        .build_cartesian_2d(0u64..max_tick, 0u64..(max_bytes + max_bytes / 10 + 1))?;
    chart
        .configure_mesh()
        .x_desc("tick")
        .y_desc("live bytes")
        .draw()?;
    chart
        .draw_series(LineSeries::new(
            vec![(0, budget), (max_tick, budget)],
            BLACK.mix(0.4).stroke_width(2),
        ))?
        .label("budget");
    let colors = [&RED, &BLUE, &GREEN, &MAGENTA];
    for (idx, run) in runs.iter().enumerate() {
        let color = colors[idx % colors.len()];
        chart
            .draw_series(LineSeries::new(
                run.ticks.iter().map(|t| (t.tick, t.live_bytes)),
                color.stroke_width(2),
            ))?
            .label(format!("{:?}", run.policy))
            .legend(move |(x, y)| {
                PathElement::new(vec![(x, y), (x + 20, y)], color.stroke_width(2))
            });
    }
    chart.configure_series_labels().border_style(BLACK).draw()?;

    let max_net_tokens = runs
        .iter()
        .map(|r| r.summary.net_completed_tokens)
        .max()
        .unwrap_or(1)
        .max(1);
    let mut bars = ChartBuilder::on(&lower)
        .caption("Net completed tokens by policy", ("sans-serif", 22))
        .margin(20)
        .x_label_area_size(40)
        .y_label_area_size(70)
        .build_cartesian_2d(
            0usize..runs.len(),
            0u64..(max_net_tokens + max_net_tokens / 5 + 1),
        )?;
    bars.configure_mesh()
        .disable_x_mesh()
        .x_desc("policy (unsafe policies marked !, completion rate shown)")
        .y_desc("net completed tokens")
        .draw()?;
    bars.draw_series(runs.iter().enumerate().map(|(i, r)| {
        let style = if r.summary.budget_respected {
            colors[i % colors.len()].filled()
        } else {
            RED.mix(0.25).filled()
        };
        Rectangle::new([(i, 0), (i + 1, r.summary.net_completed_tokens)], style)
    }))?;
    bars.draw_series(runs.iter().enumerate().map(|(i, r)| {
        let label = if r.summary.budget_respected {
            format!(
                "{:?} {:.0}% done",
                r.policy,
                r.summary.completion_rate * 100.0
            )
        } else {
            format!(
                "{:?}! {:.0}% done",
                r.policy,
                r.summary.completion_rate * 100.0
            )
        };
        Text::new(label, (i, 0), ("sans-serif", 14).into_font())
    }))?;
    root.present()?;
    Ok(())
}
