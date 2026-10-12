# Benchmark provenance

The 120 derived instances originate from OR-Library set-cover benchmarks
`scp41`, `scpa1`, `scpnre1` and `scpcyc06`. The formal design uses five fixed
seeds per benchmark at each size. The frozen metadata records the base checksum,
sampled original rows/columns, derived seeds and scenario/penalty configuration.

Original benchmark files are deliberately excluded from this release candidate.
Their availability online does not establish a redistribution license, nor does
it establish permission to redistribute derived instances. Both require review
before publication. The synthetic family is generated locally by the supplied
code; its license also remains for the author to select.

To regenerate the derived instances, obtain the benchmark inputs from their
original source independently, verify their checksums against saved metadata,
place them in `NEW_DATA_ROOT/public_benchmarks/orlib/`, then run:

```text
python experiments/scripts/build_instances.py --data-root NEW_DATA_ROOT
```

Choose an unused data root. This generates new instances and does not alter the
saved frozen instances. No automatic third-party download or upload is used.
