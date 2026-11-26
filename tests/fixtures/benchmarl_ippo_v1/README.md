# Frozen BenchMARL policy fixture

Created on 2026-11-09 with `benchmarl.ippo`, CPU, seed 7, and eight training frames
on `rock_paper_scissors`. The manifest records the exact model and training settings.
This tiny policy is test data generated locally, independent of the expert bucket.

The test reads these checked-in bytes without training or network access. Keep them
frozen: regenerating the fixture with each API change would hide compatibility failures.
An intentional format migration must be reviewed explicitly, including the expected score.

The provider-qualified algorithm and nested Torch options exercise the same reconstruction
path as the migrated experts. The tensor checksum is verified by the public loader.
