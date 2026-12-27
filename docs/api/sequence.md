# Sequence Analysis

Functions for extracting and analyzing DNA sequences, including reverse complement operations, k-mer counting, and position weight matrix scoring.

::: pymisha.gseq_extract
    options:
      show_root_heading: true
      heading_level: 3

Use `gseq_onehot(x, codes=True)` for an `(N, L)` int8 array, one code per base.
A, C, G and T have codes 0, 1, 2 and 3 in either case. Other bases, masked
positions and padding have code 4. For intervals, `seq=` selects the genome
and strand -1 gives the reverse complement. Leave `dtype` at its default
when requesting codes.

::: pymisha.gseq_onehot
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gseq_rev
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gseq_comp
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gseq_revcomp
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.grevcomp
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gseq_kmer
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gseq_kmer_dist
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gseq_shuffle
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gseq_pwm
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gseq_pwm_hits
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gseq_pwm_edits
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gseq_potts
    options:
      show_root_heading: true
      heading_level: 3

To score sequences without a database, pass `sequences=` as a list of strings
or an `(n, model.seq_len)` int8 or uint8 array of base codes. The result has
shape `(n, bins, len(heads))` in input order. Give genomic windows instead
when applying `edits`, choosing an `anchor` or finding the genomic intervals
of the output bins.

::: pymisha.gseq_model_score
    options:
      show_root_heading: true
      heading_level: 3

For a stream of sequences, `gseq_model_score_iter` takes any iterable of
strings or of 1D code arrays and yields one such array per `model.batch_size`
rows.

::: pymisha.gseq_model_score_iter
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gseq_model_intervals
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gseq_model_info
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gseq_model_observed
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gseq_model_to_intervals
    options:
      show_root_heading: true
      heading_level: 3

## Motif Import and Export

Functions to read and write motifs in standard motif file formats (MEME, JASPAR, HOMER).

::: pymisha.gseq_read_meme
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gseq_read_jaspar
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gseq_read_homer
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gseq_write_meme
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gseq_write_jaspar
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gseq_write_homer
    options:
      show_root_heading: true
      heading_level: 3
