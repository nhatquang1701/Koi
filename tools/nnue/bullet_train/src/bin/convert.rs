//! Converts `bulletformat` text positions (`<FEN> | <score> | <result>`) to a
//! binary `.data` file. This binary does not need the `cuda` feature.

use std::process::ExitCode;

use bulletformat::{convert_from_text, ChessBoard};
use koi_bullet_train::cli::{parse_convert_args, validate_convert_paths, ParseOutcome};

fn main() -> ExitCode {
    let config = match parse_convert_args(std::env::args().skip(1)) {
        Ok(ParseOutcome::Run(config)) => config,
        Ok(ParseOutcome::Help(usage)) => {
            println!("{usage}");
            return ExitCode::SUCCESS;
        }
        Err(message) => {
            eprintln!("{message}");
            return ExitCode::from(2);
        }
    };

    if let Err(message) = validate_convert_paths(&config) {
        eprintln!("convert: {message}");
        return ExitCode::from(2);
    }

    let input = config.input.to_string_lossy();
    let output = config.output.to_string_lossy();
    match convert_from_text::<ChessBoard>(input.as_ref(), output.as_ref()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            eprintln!("convert: {error}");
            ExitCode::from(1)
        }
    }
}
