# Regenerate tests/test_data/insu_track/baseline.json from R misha.
#
# tests/test_gen_insu_track.py checks gtrack_2d_gen_insu_track against the insulation that the
# lab's Hi-C code computes with gtrack.2d.gen_insu_track (tlsrc map3c/TG3C/analyzeHiC.r, also in
# tanaylab/schic2), as the copies of it in other groups' analysis code have it: with their patch
# for missing values ("fixing NA bug") and with gtrack.2d.gen_joint_insu_prof, which sums several
# tracks. Those functions are reproduced below and run on the contacts of points_a.tsv,
# points_b.tsv and rects.tsv imported into a scratch copy of pymisha's test database; the values
# are frozen in baseline.json, so the test needs no R. Re-run only when the cases change, with R
# misha 5.24.0 or older: the 2D band of later versions cuts the bin's square one base short on two
# of its edges, and the virtual tracks of the function then miss the contacts there.
#
#   Rscript tools/generate_insu_track_baseline.R tests/testdb/trackdb/test tests/test_data/insu_track
#
# For each case:
#   joint     gtrack.2d.gen_joint_insu_prof (any number of tracks): NaN where a sum is 0
#   patched   gtrack.2d.gen_insu_prof with the patch, one track: -Inf where the ins sum is 0
#   original  gtrack.2d.gen_insu_prof without the patch, one track: NaN where a window has no
#             contact within min_diag_d of the diagonal
# patched and original are stored only at the bins where they differ from joint.
#   tol       how far joint can be from the exact value: misha's 2D virtual tracks return
#             weighted.sum as a float, so each window sum of gen_insu_prof, before the
#             near-diagonal one is subtracted from it, is rounded to 24 bits

suppressMessages(library(misha))
suppressMessages(library(jsonlite))

args <- commandArgs(trailingOnly = TRUE)
src_db <- args[1]
out <- normalizePath(args[2])
stopifnot(!is.na(src_db), dir.exists(out))

work <- tempfile("insu_track_")
dir.create(work)
file.copy(normalizePath(src_db), work, recursive = TRUE)
db <- file.path(work, basename(normalizePath(src_db)))
gdb.init(db)
options(gmultitasking = FALSE)
square <- gintervals.2d.band_intersect(gintervals.2d("chr1", 0, 10, "chr1", 0, 10), c(-20, 0))
if (square$end1 != 10 || square$start2 != 0) {
    stop("this misha cuts the bin's square to its band: use misha 5.24.0 or older")
}

gtrack.2d.import_contacts("insu_a", "x", file.path(out, "points_a.tsv"))
gtrack.2d.import_contacts("insu_b", "x", file.path(out, "points_b.tsv"))
rects <- read.delim(file.path(out, "rects.tsv"))
gtrack.2d.create("insu_rects", "x", rects[, 1:6], rects$value)

# gtrack.2d.gen_insu_prof; patch = TRUE adds the copies' "fixing NA bug" lines
gen_insu_prof <- function(track_nm, scale, res, min_diag_d = 1000, ignore_below = 0, patch = TRUE) {
    # the copies take ALLGENOME[[1]], which current misha keeps out of the global environment
    iter_1d <- giterator.intervals(intervals = gintervals.all(), iterator = res)
    iter_2d <- gintervals.2d(chroms1 = iter_1d$chrom, starts1 = iter_1d$start, ends1 = iter_1d$end,
                             chroms2 = iter_1d$chrom, starts2 = iter_1d$start, ends2 = iter_1d$end)
    gvtrack.create("obs_big", track_nm, "weighted.sum")
    gvtrack.create("obs_ins", track_nm, "weighted.sum")
    gvtrack.iterator.2d("obs_big", eshift1 = scale, sshift1 = -scale, eshift2 = scale, sshift2 = -scale)
    gvtrack.iterator.2d("obs_ins", eshift1 = 0, sshift1 = -scale, eshift2 = scale, sshift2 = 0)
    ins <- gextract("obs_big", "obs_ins", gintervals.2d.all(), iterator = iter_2d, band = c(-scale * 2, -ignore_below))
    if (min_diag_d > ignore_below) {
        ins_diag <- gextract("obs_big", "obs_ins", gintervals.2d.all(), iterator = iter_2d, band = c(-min_diag_d, -ignore_below))
    } else {
        ins_diag <- transform(ins, obs_big = 0, obs_ins = 0)
    }
    if (patch) {
        ins[is.na(ins)] <- 0
        ins_diag[is.na(ins_diag)] <- 0
    }
    # not in the copies: the bound of the rounding of the four float sums
    ins$err_big <- 2^-24 * (abs(ins$obs_big) + abs(ins_diag$obs_big))
    ins$err_ins <- 2^-24 * (abs(ins$obs_ins) + abs(ins_diag$obs_ins))
    ins$obs_big <- ins$obs_big - ins_diag$obs_big
    ins$obs_ins <- ins$obs_ins - ins_diag$obs_ins
    ins
}

# gtrack.2d.gen_joint_insu_prof
gen_joint_insu_prof <- function(track_nms, scale, res, min_diag_d = 1000, ignore_below = 0) {
    ins <- gen_insu_prof(track_nms[1], scale, res, min_diag_d, ignore_below)
    for (track in track_nms[-1]) {
        t_ins <- gen_insu_prof(track, scale, res, min_diag_d, ignore_below)
        ins$obs_big <- rowSums(cbind(ins$obs_big, t_ins$obs_big), na.rm = TRUE)
        ins$obs_ins <- rowSums(cbind(ins$obs_ins, t_ins$obs_ins), na.rm = TRUE)
        ins$err_big <- ins$err_big + t_ins$err_big
        ins$err_ins <- ins$err_ins + t_ins$err_ins
    }
    ins$obs_big[ins$obs_big == 0] <- NA
    ins$obs_ins[ins$obs_ins == 0] <- NA
    ins
}

# the values gtrack.2d.gen_insu_track writes (k_reg = 10), in the genome's bin order
bin_order <- function(prof) prof[order(match(as.character(prof$chrom1), gintervals.all()$chrom), prof$start1), ]
insu <- function(prof) {
    prof <- bin_order(prof)
    log2(prof$obs_ins / (prof$obs_big + 10))
}
# the bound of the error of insu(prof) that the float sums make (first order), and of the
# rounding of the exact value to the float the track stores
insu_tol <- function(prof) {
    prof <- bin_order(prof)
    v <- log2(prof$obs_ins / (prof$obs_big + 10))
    tol <- 1.01 * (prof$err_ins / abs(prof$obs_ins) + prof$err_big / abs(prof$obs_big + 10)) / log(2) + 2^-23 * abs(v) + 1e-12
    ifelse(is.na(v), "0", sprintf("%.3g", tol))
}

num <- function(x) ifelse(is.nan(x) | is.na(x), "NaN", ifelse(is.infinite(x), ifelse(x > 0, "Inf", "-Inf"), sprintf("%.17g", x)))
differs <- function(x, ref) {
    i <- which(!((is.na(x) & is.na(ref)) | (!is.na(x) & !is.na(ref) & x == ref)))
    list(index = I(i - 1), value = I(num(x[i])))
}

cases <- list(
    list(tracks = "insu_a", scale = 20000, res = 1000, min_diag_d = 1000),
    list(tracks = "insu_a", scale = 7500, res = 3000, min_diag_d = 3000),
    list(tracks = "insu_b", scale = 20000, res = 1000, min_diag_d = 1000),
    list(tracks = "insu_rects", scale = 10000, res = 2000, min_diag_d = 1000),
    list(tracks = "insu_rects", scale = 25000, res = 3000, min_diag_d = 500),
    list(tracks = c("insu_a", "insu_b"), scale = 20000, res = 1000, min_diag_d = 1000),
    list(tracks = c("insu_a", "insu_rects"), scale = 15000, res = 2000, min_diag_d = 2000),
    # ignore_below, of the newer copies; res divides the chromosomes, as a bin that the band leaves
    # nothing of has no row
    list(tracks = "insu_a", scale = 20000, res = 20000, min_diag_d = 8192, ignore_below = 1024),
    list(tracks = "insu_rects", scale = 20000, res = 5000, min_diag_d = 1000, ignore_below = 2500)
)

baseline <- list(misha = as.character(packageVersion("misha")), cases = list())
for (case in cases) {
    ignore_below <- if (is.null(case$ignore_below)) 0 else case$ignore_below
    prof <- gen_joint_insu_prof(case$tracks, case$scale, case$res, case$min_diag_d, ignore_below)
    joint <- insu(prof)
    res <- c(case, list(joint = num(joint), tol = insu_tol(prof)))
    if (length(case$tracks) == 1) {
        res$patched <- differs(insu(gen_insu_prof(case$tracks, case$scale, case$res, case$min_diag_d, ignore_below)), joint)
        res$original <- differs(insu(gen_insu_prof(case$tracks, case$scale, case$res, case$min_diag_d, ignore_below, patch = FALSE)), joint)
    }
    baseline$cases[[length(baseline$cases) + 1]] <- res
}

writeLines(toJSON(baseline, auto_unbox = TRUE, digits = NA, na = "null"), file.path(out, "baseline.json"))
unlink(work, recursive = TRUE)
