# P1 Spike Term (foundation models) - v3.2.0

## Contamination
- Contamination depends on which datasets the **candidate foundation model checkpoint** was pre-trained on, not on the NIOS v2 MDM.
- The NIOS v2 MDM was trained on BNCI2014_001; that is already handled by the LOSO protocol and does not by itself bar BNCI for P1.
- A candidate checkpoint pre-trained on BNCI2014_001 cannot be evaluated on BNCI2014_001.
- Use PhysionetMI or Lee2019 as the evaluation dataset, or a second dataset, unless the candidate checkpoint's pre-training list excludes BNCI2014_001.

## Baseline
- The ONNX number (0.7041) and scikit-learn number (0.6840) describe the NIOS v2 artifact, not the candidate checkpoint.
- Re-evaluate MDM on the same harness and folds as the new model before claiming improvement.

## Statistical power
- +3 pp with 9 subjects can be noise.
- Require paired 95% CI above zero.
- Confirm on a second dataset.

## Channels
- Candidate: CBraMod, revision 584cdc4159, SHA-256 a939ace9aa1e229f08391ad8bb2d197b507ae2c519a50addf087f0151b2df5c3.
- The 7 sensorimotor channels used in P9 are the reference set, in fixed order; the ACPE is convolutional, so order must be fixed and documented.
- Accepting 7 channels does not prove 7-channel performance.