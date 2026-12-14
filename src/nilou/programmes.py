"""Fixed gene programmes that define the clinical + biology baseline of the model.

PEMT15   partial epithelial-to-mesenchymal transition programme, 15 genes (HGNC symbols; list of Schinke et al., 2021).
CAF7     seven-gene fibroblast proxy (fibrillar collagens and stromal markers).
EPIDEV19 19-gene epithelial-differentiation programme.

The origin of each list and the treatment of genes that are absent from an assay are described in docs/MODEL_DEFINITION.md.
Genes absent from a data set are not used. A model requires at least MIN_PEMT of the 15 p-EMT genes, at least MIN_CAF of
the 7 CAF genes and at least MIN_EPI of the 19 differentiation genes to be present in the training gene universe.
"""

PEMT15 = ("SERPINE1 TGFBI MMP10 LAMC2 P4HA2 PDPN ITGA5 LAMA3 CDH13 TNC MMP2 EMP3 INHBA LAMB3 VIM").split()
CAF7 = ("COL1A1 COL1A2 COL3A1 DCN LUM PDGFRA FAP").split()
EPIDEV19 = ("GRHL3 OVOL1 DSC2 A2ML1 ZNF750 SERPINB2 RHCG HOPX PPL SCEL SPRR3 KRT19 KRT15 CSTB SRD5A1 CSTA IVL EMP1 TRIM29").split()

MIN_PEMT, MIN_CAF, MIN_EPI = 12, 5, 3

# Clinical input fields in the order used by the model. Unknown values are encoded as missing (empty / NA).
CLINICAL_FIELDS = ("age", "male", "late_stage", "hpvp", "site_oral", "site_oropharynx", "site_larynx",
                   "site_hypopharynx", "site_blank")
BINARY_FIELDS = tuple(c for c in CLINICAL_FIELDS if c != "age")
# Prediction horizons (months) of the survival curves stored in a model.
HORIZONS = tuple(float(m) for m in range(12, 61))
# Evaluation conventions of the development benchmark.
UNO_TAU = 60.0
IBS_WINDOW = (12.0, 36.0)
AUC_HORIZONS = (12.0, 24.0, 36.0, 48.0, 60.0)
