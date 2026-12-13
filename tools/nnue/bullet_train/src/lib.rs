//! KOI-specific bullet input/output definitions.
//!
//! These match the C++ `halfka-king-bucket-v1` feature set and the
//! `min(7, (32 - pieces) / 4)` piece-count output bucket exactly, so a network
//! trained here can be exported to the `KOI-NNUE` version 4 container.

use bulletformat::ChessBoard;
use bullet_lib::game::inputs::SparseInputType;
use bullet_lib::game::outputs::OutputBuckets;

pub mod cli;

/// Number of sparse input features (`12 king buckets * 12 planes * 64 squares`).
pub const KOI_INPUTS: usize = 9216;

/// Number of output buckets.
pub const KOI_OUTPUT_BUCKETS: usize = 8;

/// Maximum active features for a legal chess position (32 pieces).
pub const KOI_MAX_ACTIVE: usize = 32;

/// Features per king bucket: `12 planes * 64 squares`.
pub const KOI_FEATURES_PER_BUCKET: usize = 768;

/// Maps a king square (in side-to-move-normalized coordinates) to its bucket.
///
/// Mirrors `king_bucket()` in `src/koi/evaluation_features.cpp`: rank zones
/// `0..=2 -> 0`, `3..=5 -> 1`, `6..=7 -> 2`, and files are mirrored towards the
/// e-h half so that `a/e`, `b/f`, `c/g`, `d/h` share a bucket.
#[inline]
pub fn king_bucket(king_square: usize) -> usize {
    let file = king_square % 8;
    let rank = king_square / 8;
    let zone = if rank <= 2 {
        0
    } else if rank <= 5 {
        1
    } else {
        2
    };
    let mirrored_file = if file < 4 { file + 4 } else { file };
    zone * 4 + (mirrored_file - 4)
}

/// Piece-count output bucket: `min(7, (32 - pieces) / 4)`.
#[inline]
pub fn piece_count_bucket(pieces: usize) -> usize {
    ((32usize.saturating_sub(pieces)) / 4).min(KOI_OUTPUT_BUCKETS - 1)
}

/// The `halfka-king-bucket-v1` sparse input.
#[derive(Clone, Copy, Debug, Default)]
pub struct KoiHalfkaKingBucket;

impl SparseInputType for KoiHalfkaKingBucket {
    type RequiredDataType = ChessBoard;

    fn num_inputs(&self) -> usize {
        KOI_INPUTS
    }

    fn max_active(&self) -> usize {
        KOI_MAX_ACTIVE
    }

    fn map_features<F: FnMut(usize, usize)>(&self, pos: &ChessBoard, mut f: F) {
        let base = king_bucket(pos.our_ksq() as usize) * KOI_FEATURES_PER_BUCKET;
        for (piece, square) in *pos {
            let color = usize::from(piece & 8 != 0);
            let kind = usize::from(piece & 7);
            let index = base + (color * 6 + kind) * 64 + usize::from(square);
            f(index, index);
        }
    }

    fn shorthand(&self) -> String {
        "9216".to_string()
    }

    fn description(&self) -> String {
        "Koi halfka-king-bucket-v1 (12 king buckets, 12 planes, 64 squares)".to_string()
    }
}

/// Piece-count output buckets used by the v4 container.
#[derive(Clone, Copy, Debug, Default)]
pub struct KoiOutputBuckets;

impl OutputBuckets<ChessBoard> for KoiOutputBuckets {
    const BUCKETS: usize = KOI_OUTPUT_BUCKETS;

    fn bucket(&self, pos: &ChessBoard) -> u8 {
        piece_count_bucket(pos.occ().count_ones() as usize) as u8
    }
}

/// Threat-pairs bucket width: four attacker families over 576 offsets each.
pub const KOI_THREAT_FEATURES_PER_BUCKET: usize = 2304;
/// Total threat inputs: twelve king buckets times 2304 offsets.
pub const KOI_THREAT_INPUTS: usize = 12 * KOI_THREAT_FEATURES_PER_BUCKET;
/// Combined v5 inputs: group A (halfka-king-bucket-v1) plus group B (threat-pairs-v1).
pub const KOI_V5_INPUTS: usize = KOI_INPUTS + KOI_THREAT_INPUTS;
/// Sparse capacity of the combined v5 encoder (group A <= 32, group B <= 128).
pub const KOI_V5_MAX_ACTIVE: usize = 160;

const THREAT_PAWN_OFFSET: usize = 0;
const THREAT_KNIGHT_OFFSET: usize = 384;
const THREAT_SLIDER_OFFSET: usize = 768;
const THREAT_SLIDER_STRIDE: usize = 384;
const THREAT_KING_OFFSET: usize = 1920;

const fn build_step_table(steps: &[(i32, i32); 8]) -> [u64; 64] {
    let mut table = [0u64; 64];
    let mut sq = 0usize;
    while sq < 64 {
        let file = (sq % 8) as i32;
        let rank = (sq / 8) as i32;
        let mut mask = 0u64;
        let mut i = 0usize;
        while i < 8 {
            let f = file + steps[i].0;
            let r = rank + steps[i].1;
            if f >= 0 && f < 8 && r >= 0 && r < 8 {
                mask |= 1u64 << ((r * 8 + f) as usize);
            }
            i += 1;
        }
        table[sq] = mask;
        sq += 1;
    }
    table
}

const fn build_pawn_table(white: bool) -> [u64; 64] {
    let mut table = [0u64; 64];
    let mut sq = 0usize;
    while sq < 64 {
        let file = sq % 8;
        let mut mask = 0u64;
        if white {
            if file > 0 && sq + 7 < 64 {
                mask |= 1u64 << (sq + 7);
            }
            if file < 7 && sq + 9 < 64 {
                mask |= 1u64 << (sq + 9);
            }
        } else {
            if file < 7 && sq >= 7 {
                mask |= 1u64 << (sq - 7);
            }
            if file > 0 && sq >= 9 {
                mask |= 1u64 << (sq - 9);
            }
        }
        table[sq] = mask;
        sq += 1;
    }
    table
}

const fn build_ray_table(df: i32, dr: i32) -> [u64; 64] {
    let mut table = [0u64; 64];
    let mut sq = 0usize;
    while sq < 64 {
        let mut f = (sq % 8) as i32 + df;
        let mut r = (sq / 8) as i32 + dr;
        let mut mask = 0u64;
        while f >= 0 && f < 8 && r >= 0 && r < 8 {
            mask |= 1u64 << ((r * 8 + f) as usize);
            f += df;
            r += dr;
        }
        table[sq] = mask;
        sq += 1;
    }
    table
}

const KNIGHT_ATTACKS: [u64; 64] = build_step_table(&[
    (1, 2),
    (2, 1),
    (2, -1),
    (1, -2),
    (-1, -2),
    (-2, -1),
    (-2, 1),
    (-1, 2),
]);
const KING_ATTACKS: [u64; 64] = build_step_table(&[
    (1, 0),
    (1, 1),
    (0, 1),
    (-1, 1),
    (-1, 0),
    (-1, -1),
    (0, -1),
    (1, -1),
]);
const WHITE_PAWN_ATTACKS: [u64; 64] = build_pawn_table(true);
const BLACK_PAWN_ATTACKS: [u64; 64] = build_pawn_table(false);

const RAY_N: [u64; 64] = build_ray_table(0, 1);
const RAY_S: [u64; 64] = build_ray_table(0, -1);
const RAY_E: [u64; 64] = build_ray_table(1, 0);
const RAY_W: [u64; 64] = build_ray_table(-1, 0);
const RAY_NE: [u64; 64] = build_ray_table(1, 1);
const RAY_NW: [u64; 64] = build_ray_table(-1, 1);
const RAY_SE: [u64; 64] = build_ray_table(1, -1);
const RAY_SW: [u64; 64] = build_ray_table(-1, -1);

#[inline]
fn positive_ray_attacks(ray: u64, occupancy: u64, ray_table: &[u64; 64]) -> u64 {
    let blockers = ray & occupancy;
    if blockers != 0 {
        let blocker_sq = blockers.trailing_zeros() as usize;
        ray ^ ray_table[blocker_sq]
    } else {
        ray
    }
}

#[inline]
fn negative_ray_attacks(ray: u64, occupancy: u64, ray_table: &[u64; 64]) -> u64 {
    let blockers = ray & occupancy;
    if blockers != 0 {
        let blocker_sq = 63 - blockers.leading_zeros() as usize;
        ray ^ ray_table[blocker_sq]
    } else {
        ray
    }
}

#[inline]
fn bishop_attacks(square: usize, occupancy: u64) -> u64 {
    positive_ray_attacks(RAY_NE[square], occupancy, &RAY_NE)
        | positive_ray_attacks(RAY_NW[square], occupancy, &RAY_NW)
        | negative_ray_attacks(RAY_SE[square], occupancy, &RAY_SE)
        | negative_ray_attacks(RAY_SW[square], occupancy, &RAY_SW)
}

#[inline]
fn rook_attacks(square: usize, occupancy: u64) -> u64 {
    positive_ray_attacks(RAY_N[square], occupancy, &RAY_N)
        | positive_ray_attacks(RAY_E[square], occupancy, &RAY_E)
        | negative_ray_attacks(RAY_S[square], occupancy, &RAY_S)
        | negative_ray_attacks(RAY_W[square], occupancy, &RAY_W)
}

#[inline]
fn threat_offset(
    attacker_kind: usize,
    attacker_square: usize,
    victim_square: usize,
    victim_kind: usize,
) -> usize {
    match attacker_kind {
        0 => THREAT_PAWN_OFFSET + victim_kind * 64 + victim_square,
        1 => THREAT_KNIGHT_OFFSET + victim_kind * 64 + victim_square,
        2 => THREAT_SLIDER_OFFSET + attacker_square * 6 + victim_kind,
        3 => THREAT_SLIDER_OFFSET + THREAT_SLIDER_STRIDE + attacker_square * 6 + victim_kind,
        4 => {
            THREAT_SLIDER_OFFSET + 2 * THREAT_SLIDER_STRIDE + attacker_square * 6 + victim_kind
        }
        _ => THREAT_KING_OFFSET + victim_kind * 64 + victim_square,
    }
}

/// Combined v5 input: group A `halfka-king-bucket-v1` plus group B
/// `threat-pairs-v1`.  Every attack relation in the position is encoded for
/// both perspectives (the relation set is mirrored, not filtered), which keeps
/// the side-to-move and non-side-to-move feature counts identical.
#[derive(Clone, Copy, Debug, Default)]
pub struct KoiHalfkaThreat;

impl SparseInputType for KoiHalfkaThreat {
    type RequiredDataType = ChessBoard;

    fn num_inputs(&self) -> usize {
        KOI_V5_INPUTS
    }

    fn max_active(&self) -> usize {
        KOI_V5_MAX_ACTIVE
    }

    fn map_features<F: FnMut(usize, usize)>(&self, pos: &ChessBoard, mut f: F) {
        let our_king = pos.our_ksq() as usize;
        let their_king = pos.opp_ksq() as usize;
        let stm_bucket = king_bucket(our_king);
        let ntm_bucket = king_bucket(their_king);
        let stm_base = stm_bucket * KOI_FEATURES_PER_BUCKET;
        let ntm_base = ntm_bucket * KOI_FEATURES_PER_BUCKET;
        let stm_threat_base = KOI_INPUTS + stm_bucket * KOI_THREAT_FEATURES_PER_BUCKET;
        let ntm_threat_base = KOI_INPUTS + ntm_bucket * KOI_THREAT_FEATURES_PER_BUCKET;

        let mut own_occupancy = 0u64;
        let mut enemy_occupancy = 0u64;
        let mut kinds = [0u8; 64];
        let mut pieces = [(0u8, 0usize); 32];
        let mut piece_count = 0usize;
        for (piece, square) in *pos {
            let square = square as usize;
            if piece & 8 == 0 {
                own_occupancy |= 1u64 << square;
            } else {
                enemy_occupancy |= 1u64 << square;
            }
            kinds[square] = piece & 7;
            if piece_count < 32 {
                pieces[piece_count] = (piece, square);
                piece_count += 1;
            }
        }
        let occupancy = pos.occ();
        let active_pieces = &pieces[..piece_count];

        // Group A: one pair per piece, colour planes swapped in the ntm view.
        for &(piece, square) in active_pieces {
            let color = usize::from(piece & 8 != 0);
            let kind = usize::from(piece & 7);
            let stm = stm_base + (color * 6 + kind) * 64 + square;
            let ntm = ntm_base + ((1 - color) * 6 + kind) * 64 + (square ^ 56);
            f(stm, ntm);
        }

        // Group B: one pair per attack relation, squares mirrored in the ntm view.
        // Stack buffer avoids heap allocation for all legal chess positions (<= 256 attack edges).
        let mut stack_pairs = [(0usize, 0usize); 256];
        let mut stack_len = 0usize;
        let mut overflow_pairs: Vec<(usize, usize)> = Vec::new();
        for &(piece, square) in active_pieces {
            let kind = usize::from(piece & 7);
            let white = piece & 8 == 0;
            let attacks = match kind {
                0 => {
                    if white {
                        WHITE_PAWN_ATTACKS[square]
                    } else {
                        BLACK_PAWN_ATTACKS[square]
                    }
                }
                1 => KNIGHT_ATTACKS[square],
                2 => bishop_attacks(square, occupancy),
                3 => rook_attacks(square, occupancy),
                4 => bishop_attacks(square, occupancy) | rook_attacks(square, occupancy),
                _ => KING_ATTACKS[square],
            };
            let targets = if white { enemy_occupancy } else { own_occupancy };
            let mut victims = attacks & targets;
            while victims != 0 {
                let victim_square = victims.trailing_zeros() as usize;
                victims &= victims - 1;
                let victim_kind = usize::from(kinds[victim_square]);
                let stm = stm_threat_base
                    + threat_offset(kind, square, victim_square, victim_kind);
                let ntm = ntm_threat_base
                    + threat_offset(kind, square ^ 56, victim_square ^ 56, victim_kind);
                if overflow_pairs.is_empty() && stack_len < stack_pairs.len() {
                    stack_pairs[stack_len] = (stm, ntm);
                    stack_len += 1;
                } else {
                    if overflow_pairs.is_empty() {
                        overflow_pairs.extend_from_slice(&stack_pairs[..stack_len]);
                    }
                    overflow_pairs.push((stm, ntm));
                }
            }
        }
        if overflow_pairs.is_empty() {
            let slice = &mut stack_pairs[..stack_len];
            slice.sort_unstable();
            let mut prev: Option<(usize, usize)> = None;
            for &(stm, ntm) in slice.iter() {
                if prev != Some((stm, ntm)) {
                    f(stm, ntm);
                    prev = Some((stm, ntm));
                }
            }
        } else {
            overflow_pairs.sort_unstable();
            overflow_pairs.dedup();
            for (stm, ntm) in overflow_pairs {
                f(stm, ntm);
            }
        }
    }

    fn shorthand(&self) -> String {
        "36864".to_string()
    }

    fn description(&self) -> String {
        "Koi halfka-king-bucket-v1 + threat-pairs-v1 (36864 inputs)".to_string()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn king_bucket_matches_the_cpp_table() {
        assert_eq!(king_bucket(0), 0); // a1
        assert_eq!(king_bucket(7), 3); // h1
        assert_eq!(king_bucket(24), 4); // a4
        assert_eq!(king_bucket(52), 8); // e7
        assert_eq!(king_bucket(63), 11); // h8
    }

    #[test]
    fn output_buckets_follow_the_piece_count() {
        assert_eq!(piece_count_bucket(32), 0);
        assert_eq!(piece_count_bucket(16), 4);
        assert_eq!(piece_count_bucket(8), 6);
        assert_eq!(piece_count_bucket(4), 7);
        assert_eq!(piece_count_bucket(2), 7);
    }

    #[test]
    fn precomputed_attack_tables_match_geometry() {
        // e4 = 28: knight attacks 8 squares, king attacks 8 squares
        assert_eq!(KNIGHT_ATTACKS[28].count_ones(), 8);
        assert_eq!(KING_ATTACKS[28].count_ones(), 8);
        // a1 = 0: knight attacks b3 (17) and c2 (10)
        assert_eq!(KNIGHT_ATTACKS[0], (1u64 << 17) | (1u64 << 10));
        // e2 = 12: white pawn attacks d3 (19) and f3 (21)
        assert_eq!(WHITE_PAWN_ATTACKS[12], (1u64 << 19) | (1u64 << 21));
        // e7 = 52: black pawn attacks d6 (43) and f6 (45)
        assert_eq!(BLACK_PAWN_ATTACKS[52], (1u64 << 43) | (1u64 << 45));
        // Rook from d4 (27) with blockers on d6 (43) and f4 (29) stops at blockers inclusive.
        let occ = (1u64 << 43) | (1u64 << 29);
        let r_att = rook_attacks(27, occ);
        assert_ne!(r_att & (1u64 << 43), 0);
        assert_eq!(r_att & (1u64 << 51), 0);
        assert_ne!(r_att & (1u64 << 29), 0);
        assert_eq!(r_att & (1u64 << 30), 0);
        // Bishop from d4 (27) with blocker on f6 (45) stops at f6 inclusive.
        let b_att = bishop_attacks(27, 1u64 << 45);
        assert_ne!(b_att & (1u64 << 45), 0);
        assert_eq!(b_att & (1u64 << 54), 0);
        assert_ne!(b_att & (1u64 << 0), 0); // a1 reachable
    }
}
