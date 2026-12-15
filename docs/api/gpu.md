# GPU

!!! note
    Once torch is imported the process has threads, and pymisha's multitasking forks. In a process that uses torch, run CPU `gextract` calls inside `pm.gwith_config(multitasking=False)`, as in DataLoader workers.

Track expressions and virtual tracks evaluated with torch, on a GPU or on the CPU. Needs torch, which pymisha imports only when one of these is called. See [Values on a GPU](../guides/ml.md#values-on-a-gpu) in the Machine Learning guide.

`gextract`, `gextract_variants`, `gscreen`, `gsummary`, `gquantiles`, `gdist`, `gcor`, `glookup`, `gpartition`, `gtrack_create`, `gextract_matrix` and `gextract_windows` take `device=` to compute their expression values on the device and return their usual result; see each function.

::: pymisha.gextract_torch
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.GpuWindows
    options:
      show_root_heading: true
      heading_level: 3
      members:
        - batches
        - extract

::: pymisha.gpu_clear
    options:
      show_root_heading: true
      heading_level: 3

## Edited sequences

Windows of the genome (or any sequences) with edits applied, as a tensor on the device: substitutions and saturation mutagenesis, implanted motifs, insertions, deletions, transplanted and reverse-complemented segments, shuffles. The `gseq_edit_*` functions make edits as DataFrames and need no torch; `gseq_extract_edited` applies them. See [Edited sequences for model interpretation](../guides/ml.md#edited-sequences-for-model-interpretation).

::: pymisha.gseq_extract_edited
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gseq_edit_implant
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gseq_edit_insert
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gseq_edit_delete
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gseq_edit_transplant
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gseq_edit_revcomp
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gseq_edit_shuffle
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gseq_edit_ism
    options:
      show_root_heading: true
      heading_level: 3

::: pymisha.gseq_pwm_sample
    options:
      show_root_heading: true
      heading_level: 3
