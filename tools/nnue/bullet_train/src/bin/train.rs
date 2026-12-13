//! Trains a Koi NNUE network with bullet.
//!
//! `--arch v5` (the default) mirrors the C++ v5 inference path: one shared
//! 36864-input sparse affine feature transformer over both perspectives,
//! CReLU, full-width cross-perspective pair products, one 32-unit CReLU hidden
//! layer, and one linear output per piece-count bucket. `--arch v4` keeps the
//! original 9216-input network with within-perspective pair products so the
//! existing export path stays available. Targets are centipawns divided by 100
//! (`eval_scale = 100`), so the raw network output is directly quantizable to
//! the matching `KOI-NNUE` container version.

use std::process::ExitCode;

use bullet_lib::nn::optimiser::AdamW;
use bullet_lib::trainer::save::SavedFormat;
use bullet_lib::trainer::schedule::{lr, wdl, TrainingSchedule, TrainingSteps};
use bullet_lib::trainer::settings::LocalSettings;
use bullet_lib::value::loader::DirectSequentialDataLoader;
use bullet_lib::value::ValueTrainerBuilder;
use koi_bullet_train::cli::{parse_train_args, validate_train_paths, ParseOutcome};
use koi_bullet_train::{
    KoiHalfkaKingBucket, KoiHalfkaThreat, KoiOutputBuckets, KOI_INPUTS, KOI_OUTPUT_BUCKETS,
    KOI_V5_INPUTS,
};

fn main() -> ExitCode {
    let config = match parse_train_args(std::env::args().skip(1)) {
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

    if let Err(message) = validate_train_paths(&config) {
        eprintln!("bullet_train: {message}");
        return ExitCode::from(2);
    }

    if let Err(error) = std::fs::create_dir_all(&config.out) {
        eprintln!("bullet_train: cannot create {}: {error}", config.out.display());
        return ExitCode::from(1);
    }

    println!(
        "bullet training start net={} hidden={} batch={} batches_per_superbatch={} superbatches={}",
        config.net_id, config.hidden, config.batch, config.batches_per_superbatch, config.superbatches
    );

    let schedule = TrainingSchedule {
        net_id: config.net_id.clone(),
        eval_scale: 100.0,
        steps: TrainingSteps {
            batch_size: config.batch,
            batches_per_superbatch: config.batches_per_superbatch,
            start_superbatch: 1,
            end_superbatch: config.superbatches,
        },
        wdl_scheduler: wdl::ConstantWDL { value: config.wdl },
        lr_scheduler: lr::CosineDecayLR {
            initial_lr: config.lr,
            final_lr: config.final_lr,
            final_superbatch: config.superbatches,
        },
        save_rate: config.save_rate,
    };

    let test_path = config.test.as_ref().map(|path| path.to_string_lossy().into_owned());
    let output_directory = config.out.to_string_lossy().into_owned();
    let settings = LocalSettings {
        threads: config.threads,
        test_set: test_path
            .as_deref()
            .map(|path| bullet_lib::trainer::settings::TestDataset { path, freq: 10 }),
        output_directory: output_directory.as_str(),
        batch_queue_size: 32,
    };

    let data_path = config.data.to_string_lossy().into_owned();
    let loader = DirectSequentialDataLoader::new(&[data_path.as_str()]);

    if config.arch == "v5" {
        let save_format = [
            SavedFormat::id("l0w"),
            SavedFormat::id("l0b"),
            SavedFormat::id("l1w"),
            SavedFormat::id("l1b"),
            SavedFormat::id("l2w"),
            SavedFormat::id("l2b"),
        ];

        let mut trainer = ValueTrainerBuilder::default()
            .optimiser(AdamW)
            .inputs(KoiHalfkaThreat)
            .dual_perspective()
            .output_buckets(KoiOutputBuckets)
            .save_format(&save_format)
            .loss_fn(|output, target| output.sigmoid().squared_error(target))
            .seed(config.seed)
            .build(|builder, stm_inputs, ntm_inputs, output_buckets| {
                let l0 = builder.new_affine("l0", KOI_V5_INPUTS, config.hidden);
                let stm_hidden = l0.forward(stm_inputs).crelu();
                let ntm_hidden = l0.forward(ntm_inputs).crelu();
                let pairs = stm_hidden * ntm_hidden;
                let l1 = builder.new_affine("l1", config.hidden, config.l1_units);
                let l1_act = l1.forward(pairs).crelu();
                let l2 = builder.new_affine("l2", config.l1_units, KOI_OUTPUT_BUCKETS);
                l2.forward(l1_act).select(output_buckets)
            });

        trainer.run(&schedule, &settings, &loader);
    } else {
        let save_format = [
            SavedFormat::id("l0w"),
            SavedFormat::id("l0b"),
            SavedFormat::id("l1w"),
            SavedFormat::id("l1b"),
        ];

        let mut trainer = ValueTrainerBuilder::default()
            .optimiser(AdamW)
            .inputs(KoiHalfkaKingBucket)
            .output_buckets(KoiOutputBuckets)
            .save_format(&save_format)
            .loss_fn(|output, target| output.sigmoid().squared_error(target))
            .seed(config.seed)
            .build(|builder, stm_inputs, output_buckets| {
                let l0 = builder.new_affine("l0", KOI_INPUTS, config.hidden);
                let l1 = builder.new_affine("l1", config.hidden / 2, KOI_OUTPUT_BUCKETS);
                let first_half = |start: usize, end: usize| {
                    l0.slice(start, end).forward(stm_inputs).crelu()
                };
                let pairs = first_half(0, config.hidden / 2)
                    * first_half(config.hidden / 2, config.hidden);
                l1.forward(pairs).select(output_buckets)
            });

        trainer.run(&schedule, &settings, &loader);
    }

    println!("bullet training finished net={}", config.net_id);
    ExitCode::SUCCESS
}
