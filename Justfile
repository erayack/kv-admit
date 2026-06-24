check:
	cargo fmt --check
	cargo clippy -- -D warnings
	cargo test

fmt:
	cargo fmt

demo:
	cargo run -- --seed 7 --count 200 --budget-bytes 1073741824 --quantile-k 2.0 --out-dir out
