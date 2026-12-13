//! Shared CLI parsing and path validation for the `convert` and `bullet_train`
//! binaries so both can be unit-tested without requiring CUDA.

use std::ffi::OsString;
use std::path::{Component, Path, PathBuf};

/// Result of parsing command-line arguments.
#[derive(Clone, Debug, PartialEq)]
pub enum ParseOutcome<T> {
    Run(T),
    Help(String),
}

/// Validated arguments for the `convert` binary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ConvertConfig {
    pub input: PathBuf,
    pub output: PathBuf,
}

/// Validated arguments for the `bullet_train` binary.
#[derive(Clone, Debug, PartialEq)]
pub struct TrainConfig {
    pub data: PathBuf,
    pub test: Option<PathBuf>,
    pub out: PathBuf,
    pub net_id: String,
    pub arch: String,
    pub hidden: usize,
    pub l1_units: usize,
    pub batch: usize,
    pub batches_per_superbatch: usize,
    pub superbatches: usize,
    pub lr: f32,
    pub final_lr: f32,
    pub seed: u64,
    pub threads: usize,
    pub save_rate: usize,
    pub wdl: f32,
}

pub fn convert_usage() -> String {
    "usage: convert <input.txt> <output.data>".to_string()
}

pub fn train_usage() -> String {
    [
        "usage: bullet_train --data <file.data> --out <dir> [options]",
        "",
        "options:",
        "  -h, --help                    show this help message",
        "  --test <file.data>            validation dataset (optional)",
        "  --arch <v4|v5>                architecture (default v5)",
        "  --net-id <name>               checkpoint name (default koi-v5)",
        "  --hidden <n>                  hidden units, even (default 1536 for v5, 1024 for v4)",
        "  --l1-units <n>                v5 hidden layer units (default 32)",
        "  --batch <n>                   batch size (default 8192)",
        "  --batches-per-superbatch <n>  batches per superbatch (default 610)",
        "  --superbatches <n>            total superbatches (default 100)",
        "  --lr <f>                      initial learning rate (default 0.002)",
        "  --final-lr <f>                final learning rate (default 0.0002)",
        "  --seed <n>                    rng seed (default 20260916)",
        "  --threads <n>                 data loader threads (default 4)",
        "  --save-rate <n>               save every N superbatches (default 10)",
        "  --wdl <f>                     result blend weight, 0 ignores the result (default 0.5)",
    ]
    .join("\n")
}

fn lexically_normalize(path: &Path) -> PathBuf {
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                if !normalized.pop() {
                    normalized.push(component.as_os_str());
                }
            }
            other => normalized.push(other.as_os_str()),
        }
    }
    normalized
}

fn canonicalize_best_effort(path: &Path) -> PathBuf {
    if let Ok(canonical) = std::fs::canonicalize(path) {
        return canonical;
    }
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else if let Ok(cwd) = std::env::current_dir() {
        cwd.join(path)
    } else {
        path.to_path_buf()
    };
    let normalized = lexically_normalize(&absolute);
    let mut suffix: Vec<OsString> = Vec::new();
    let mut cursor = normalized.as_path();
    loop {
        if let Ok(canonical) = std::fs::canonicalize(cursor) {
            let mut result = canonical;
            for part in suffix.into_iter().rev() {
                result.push(part);
            }
            return result;
        }
        match (cursor.file_name(), cursor.parent()) {
            (Some(name), Some(parent)) => {
                suffix.push(name.to_os_string());
                cursor = parent;
            }
            _ => return normalized,
        }
    }
}

pub fn paths_alias(first: &Path, second: &Path) -> bool {
    let a = canonicalize_best_effort(first);
    let b = canonicalize_best_effort(second);
    #[cfg(windows)]
    {
        a.to_string_lossy().to_lowercase() == b.to_string_lossy().to_lowercase()
    }
    #[cfg(not(windows))]
    {
        a == b
    }
}

fn validate_existing_regular_file(path: &Path, label: &str) -> Result<(), String> {
    if path.as_os_str().is_empty() {
        return Err(format!("{label} path must be non-empty"));
    }
    let metadata = std::fs::metadata(path)
        .map_err(|error| format!("{label} is not accessible ({}): {error}", path.display()))?;
    if !metadata.is_file() {
        return Err(format!(
            "{label} is not a regular file: {}",
            path.display()
        ));
    }
    Ok(())
}

/// Parses argv (excluding the program name) for `convert`.
pub fn parse_convert_args<I, S>(args: I) -> Result<ParseOutcome<ConvertConfig>, String>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    let args: Vec<String> = args.into_iter().map(Into::into).collect();
    if args.len() == 1 && (args[0] == "-h" || args[0] == "--help") {
        return Ok(ParseOutcome::Help(convert_usage()));
    }
    if args.len() != 2 {
        return Err(convert_usage());
    }
    if args[0].is_empty() || args[1].is_empty() {
        return Err("input and output paths must be non-empty".to_string());
    }
    Ok(ParseOutcome::Run(ConvertConfig {
        input: PathBuf::from(&args[0]),
        output: PathBuf::from(&args[1]),
    }))
}

/// Validates input/output paths for `convert` before opening files.
pub fn validate_convert_paths(config: &ConvertConfig) -> Result<(), String> {
    validate_existing_regular_file(&config.input, "input file")?;
    if config.output.as_os_str().is_empty() {
        return Err("output path must be non-empty".to_string());
    }
    if let Ok(metadata) = std::fs::metadata(&config.output) {
        if metadata.is_dir() {
            return Err(format!(
                "output path is a directory: {}",
                config.output.display()
            ));
        }
    }
    if let Some(parent) = config.output.parent() {
        if !parent.as_os_str().is_empty() {
            if let Ok(metadata) = std::fs::metadata(parent) {
                if !metadata.is_dir() {
                    return Err(format!(
                        "output parent is not a directory: {}",
                        parent.display()
                    ));
                }
            }
        }
    }
    if paths_alias(&config.input, &config.output) {
        return Err(format!(
            "input and output paths must differ: {}",
            config.input.display()
        ));
    }
    Ok(())
}

fn validate_net_id(net_id: &str) -> Result<(), String> {
    if net_id.trim().is_empty() {
        return Err("--net-id must be non-empty".to_string());
    }
    if net_id.contains('/') || net_id.contains('\\') || net_id.contains('\0') || net_id.contains("..") {
        return Err("--net-id must not contain path separators or '..'".to_string());
    }
    Ok(())
}

/// Parses argv (excluding the program name) for `bullet_train`.
pub fn parse_train_args<I, S>(args: I) -> Result<ParseOutcome<TrainConfig>, String>
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    let mut data = None;
    let mut test = None;
    let mut out = None;
    let mut arch = String::from("v5");
    let mut net_id = String::from("koi-v5");
    let mut net_id_set = false;
    let mut hidden = 1536usize;
    let mut hidden_set = false;
    let mut l1_units = 32usize;
    let mut batch = 8192usize;
    let mut batches_per_superbatch = 610usize;
    let mut superbatches = 100usize;
    let mut lr = 0.002f32;
    let mut final_lr = 0.0002f32;
    let mut seed = 20260916u64;
    let mut threads = 4usize;
    let mut save_rate = 10usize;
    let mut wdl = 0.5f32;

    let args: Vec<String> = args.into_iter().map(Into::into).collect();
    let mut index = 0;
    while index < args.len() {
        let flag = args[index].as_str();
        if flag == "--help" || flag == "-h" {
            return Ok(ParseOutcome::Help(train_usage()));
        }
        let known_flag = matches!(
            flag,
            "--data"
                | "--test"
                | "--out"
                | "--arch"
                | "--net-id"
                | "--hidden"
                | "--l1-units"
                | "--batch"
                | "--batches-per-superbatch"
                | "--superbatches"
                | "--lr"
                | "--final-lr"
                | "--seed"
                | "--threads"
                | "--save-rate"
                | "--wdl"
        );
        if !known_flag {
            return Err(format!("unknown argument {flag}\n\n{}", train_usage()));
        }
        let value = args
            .get(index + 1)
            .ok_or_else(|| format!("missing value for {flag}"))?;
        match flag {
            "--data" => {
                if value.is_empty() {
                    return Err("--data must be non-empty".to_string());
                }
                data = Some(PathBuf::from(value));
            }
            "--test" => {
                if value.is_empty() {
                    return Err("--test must be non-empty".to_string());
                }
                test = Some(PathBuf::from(value));
            }
            "--out" => {
                if value.is_empty() {
                    return Err("--out must be non-empty".to_string());
                }
                out = Some(PathBuf::from(value));
            }
            "--arch" => arch = value.clone(),
            "--net-id" => {
                net_id = value.clone();
                net_id_set = true;
            }
            "--hidden" => {
                hidden = value.parse().map_err(|_| "bad --hidden".to_string())?;
                hidden_set = true;
            }
            "--l1-units" => {
                l1_units = value.parse().map_err(|_| "bad --l1-units".to_string())?
            }
            "--batch" => batch = value.parse().map_err(|_| "bad --batch".to_string())?,
            "--batches-per-superbatch" => {
                batches_per_superbatch = value
                    .parse()
                    .map_err(|_| "bad --batches-per-superbatch".to_string())?
            }
            "--superbatches" => {
                superbatches = value
                    .parse()
                    .map_err(|_| "bad --superbatches".to_string())?
            }
            "--lr" => lr = value.parse().map_err(|_| "bad --lr".to_string())?,
            "--final-lr" => final_lr = value.parse().map_err(|_| "bad --final-lr".to_string())?,
            "--seed" => seed = value.parse().map_err(|_| "bad --seed".to_string())?,
            "--threads" => threads = value.parse().map_err(|_| "bad --threads".to_string())?,
            "--save-rate" => {
                save_rate = value.parse().map_err(|_| "bad --save-rate".to_string())?
            }
            "--wdl" => wdl = value.parse().map_err(|_| "bad --wdl".to_string())?,
            _ => unreachable!("known flag validated above"),
        }
        index += 2;
    }

    if arch != "v4" && arch != "v5" {
        return Err("--arch must be v4 or v5".to_string());
    }
    if arch == "v4" {
        if !hidden_set {
            hidden = 1024;
        }
        if !net_id_set {
            net_id = String::from("koi-v4");
        }
    }
    validate_net_id(&net_id)?;
    if hidden < 32 || hidden % 2 != 0 || hidden > 8192 {
        return Err("--hidden must be an even number between 32 and 8192".to_string());
    }
    if l1_units < 8 || l1_units > 128 {
        return Err("--l1-units must be between 8 and 128".to_string());
    }
    if batch == 0
        || superbatches == 0
        || batches_per_superbatch == 0
        || save_rate == 0
        || threads == 0
    {
        return Err(
            "--batch, --batches-per-superbatch, --superbatches, --save-rate and --threads must be positive"
                .to_string(),
        );
    }
    if !lr.is_finite() || lr <= 0.0 {
        return Err("--lr must be a finite positive number".to_string());
    }
    if !final_lr.is_finite() || final_lr < 0.0 {
        return Err("--final-lr must be a finite non-negative number".to_string());
    }
    if final_lr > lr {
        return Err("--final-lr must not exceed --lr".to_string());
    }
    if !wdl.is_finite() || !(0.0..=1.0).contains(&wdl) {
        return Err("--wdl must be between 0 and 1".to_string());
    }

    Ok(ParseOutcome::Run(TrainConfig {
        data: data.ok_or_else(|| format!("--data is required\n\n{}", train_usage()))?,
        test,
        out: out.ok_or_else(|| format!("--out is required\n\n{}", train_usage()))?,
        net_id,
        arch,
        hidden,
        l1_units,
        batch,
        batches_per_superbatch,
        superbatches,
        lr,
        final_lr,
        seed,
        threads,
        save_rate,
        wdl,
    }))
}

/// Validates filesystem paths for `bullet_train` before creating directories or
/// starting the GPU trainer.
pub fn validate_train_paths(config: &TrainConfig) -> Result<(), String> {
    validate_existing_regular_file(&config.data, "--data")?;
    if let Some(ref test_path) = config.test {
        validate_existing_regular_file(test_path, "--test")?;
    }
    if let Ok(metadata) = std::fs::metadata(&config.out) {
        if !metadata.is_dir() {
            return Err(format!(
                "--out exists and is not a directory: {}",
                config.out.display()
            ));
        }
    }
    if paths_alias(&config.out, &config.data) {
        return Err(format!(
            "--out must not alias --data: {}",
            config.out.display()
        ));
    }
    if let Some(ref test_path) = config.test {
        if paths_alias(&config.out, test_path) {
            return Err(format!(
                "--out must not alias --test: {}",
                config.out.display()
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEMP_COUNTER: AtomicU64 = AtomicU64::new(0);

    struct TempDir {
        path: PathBuf,
    }

    impl TempDir {
        fn new(prefix: &str) -> Self {
            let unique = TEMP_COUNTER.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "koi-bullet-cli-{prefix}-{}-{unique}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).expect("create temp test directory");
            Self { path }
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.path);
        }
    }

    #[test]
    fn convert_help_and_argument_count() {
        assert!(matches!(
            parse_convert_args(["--help"]).expect("help succeeds"),
            ParseOutcome::Help(text) if text.contains("usage: convert")
        ));
        assert!(matches!(
            parse_convert_args(["-h"]).expect("short help succeeds"),
            ParseOutcome::Help(_)
        ));
        assert!(parse_convert_args(std::iter::empty::<&str>()).is_err());
        assert!(parse_convert_args(["only-one"]).is_err());
        assert!(parse_convert_args(["a", "b", "c"]).is_err());
        assert!(parse_convert_args(["", "out.data"]).is_err());
        assert!(parse_convert_args(["in.txt", ""]).is_err());
    }

    #[test]
    fn convert_path_validation_rejects_directories_missing_and_aliasing() {
        let temp = TempDir::new("convert");
        let input = temp.path.join("train.txt");
        let output = temp.path.join("train.data");
        let subdir = temp.path.join("dir");
        std::fs::write(&input, "").expect("write input");
        std::fs::create_dir(&subdir).expect("create subdir");

        let ok = ConvertConfig {
            input: input.clone(),
            output: output.clone(),
        };
        assert!(validate_convert_paths(&ok).is_ok());

        let missing = ConvertConfig {
            input: temp.path.join("missing.txt"),
            output: output.clone(),
        };
        assert!(validate_convert_paths(&missing).is_err());

        let dir_input = ConvertConfig {
            input: subdir.clone(),
            output: output.clone(),
        };
        assert!(validate_convert_paths(&dir_input).is_err());

        let dir_output = ConvertConfig {
            input: input.clone(),
            output: subdir.clone(),
        };
        assert!(validate_convert_paths(&dir_output).is_err());

        let same_file = ConvertConfig {
            input: input.clone(),
            output: input.clone(),
        };
        assert!(validate_convert_paths(&same_file).is_err());

        let dotdot_alias = ConvertConfig {
            input: input.clone(),
            output: subdir.join("..").join("train.txt"),
        };
        assert!(validate_convert_paths(&dotdot_alias).is_err());

        let file_parent = ConvertConfig {
            input: input.clone(),
            output: input.join("child.data"),
        };
        assert!(validate_convert_paths(&file_parent).is_err());
    }

    #[test]
    fn train_help_and_defaults() {
        assert!(matches!(
            parse_train_args(["--help"]).expect("help succeeds"),
            ParseOutcome::Help(text) if text.contains("usage: bullet_train")
        ));
        assert!(matches!(
            parse_train_args(["-h"]).expect("short help succeeds"),
            ParseOutcome::Help(_)
        ));

        let v5 = match parse_train_args(["--data", "train.data", "--out", "ckpt"])
            .expect("v5 parses")
        {
            ParseOutcome::Run(cfg) => cfg,
            ParseOutcome::Help(_) => panic!("expected config"),
        };
        assert_eq!(v5.arch, "v5");
        assert_eq!(v5.hidden, 1536);
        assert_eq!(v5.net_id, "koi-v5");

        let v4 = match parse_train_args(["--data", "train.data", "--out", "ckpt", "--arch", "v4"])
            .expect("v4 parses")
        {
            ParseOutcome::Run(cfg) => cfg,
            ParseOutcome::Help(_) => panic!("expected config"),
        };
        assert_eq!(v4.arch, "v4");
        assert_eq!(v4.hidden, 1024);
        assert_eq!(v4.net_id, "koi-v4");
    }

    #[test]
    fn train_rejects_invalid_flags_and_hyperparameters() {
        let unknown_last = parse_train_args(["--bogus"]).unwrap_err();
        assert!(unknown_last.contains("unknown argument --bogus"));

        let missing_value = parse_train_args(["--data"]).unwrap_err();
        assert!(missing_value.contains("missing value for --data"));

        for bad_args in [
            vec!["--data", "d", "--out", "o", "--threads", "0"],
            vec!["--data", "d", "--out", "o", "--lr", "0"],
            vec!["--data", "d", "--out", "o", "--lr", "-0.001"],
            vec!["--data", "d", "--out", "o", "--lr", "NaN"],
            vec!["--data", "d", "--out", "o", "--lr", "inf"],
            vec!["--data", "d", "--out", "o", "--final-lr", "-0.0001"],
            vec!["--data", "d", "--out", "o", "--final-lr", "NaN"],
            vec!["--data", "d", "--out", "o", "--lr", "0.001", "--final-lr", "0.002"],
            vec!["--data", "d", "--out", "o", "--wdl", "NaN"],
            vec!["--data", "d", "--out", "o", "--wdl", "1.1"],
            vec!["--data", "d", "--out", "o", "--net-id", ""],
            vec!["--data", "d", "--out", "o", "--net-id", "../escape"],
            vec!["--data", "d", "--out", "o", "--net-id", "a/b"],
            vec!["--data", "", "--out", "o"],
            vec!["--data", "d", "--out", ""],
            vec!["--data", "d", "--out", "o", "--test", ""],
        ] {
            assert!(
                parse_train_args(bad_args.iter().copied()).is_err(),
                "expected error for {:?}",
                bad_args
            );
        }

        // Edge case: constant learning rate (final_lr == lr) and zero final_lr are valid.
        assert!(parse_train_args([
            "--data", "d", "--out", "o", "--lr", "0.001", "--final-lr", "0.001"
        ])
        .is_ok());
        assert!(parse_train_args([
            "--data", "d", "--out", "o", "--lr", "0.001", "--final-lr", "0.0"
        ])
        .is_ok());
    }

    #[test]
    fn train_path_validation_checks_inputs_and_output_dir() {
        let temp = TempDir::new("train");
        let data = temp.path.join("train.data");
        let test_data = temp.path.join("val.data");
        let existing_file = temp.path.join("not-a-dir");
        let out_dir = temp.path.join("checkpoints");
        std::fs::write(&data, b"data").expect("write data");
        std::fs::write(&test_data, b"val").expect("write test");
        std::fs::write(&existing_file, b"file").expect("write file");

        let base = match parse_train_args([
            "--data",
            data.to_str().unwrap(),
            "--test",
            test_data.to_str().unwrap(),
            "--out",
            out_dir.to_str().unwrap(),
        ])
        .expect("parse base")
        {
            ParseOutcome::Run(cfg) => cfg,
            ParseOutcome::Help(_) => panic!("expected config"),
        };
        assert!(validate_train_paths(&base).is_ok());

        let mut dir_as_data = base.clone();
        dir_as_data.data = temp.path.clone();
        assert!(validate_train_paths(&dir_as_data).is_err());

        let mut missing_test = base.clone();
        missing_test.test = Some(temp.path.join("missing.data"));
        assert!(validate_train_paths(&missing_test).is_err());

        let mut file_as_out = base.clone();
        file_as_out.out = existing_file;
        assert!(validate_train_paths(&file_as_out).is_err());

        let mut out_aliases_data = base.clone();
        out_aliases_data.out = data;
        assert!(validate_train_paths(&out_aliases_data).is_err());
    }
}
