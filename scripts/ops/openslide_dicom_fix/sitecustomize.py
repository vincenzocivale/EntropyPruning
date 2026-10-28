"""Auto-imported by every Python process that has this directory on PYTHONPATH (``preprocess.run_trident_preprocessing`` adds
it for the TRIDENT subprocesses and their workers). Installs the OpenSlide DICOM YBR_ICT colour fix
(``src/wsi_pipeline/dicom_sm.py``): OpenSlide 4.0.1 returns raw YCbCr for Aperio "J2K/YUV16" DICOM frames (CPTAC OV/UCEC).
A no-op for every other slide, and silent when openslide or the repo is unavailable."""
try:
    from src.wsi_pipeline.dicom_sm import install_openslide_ybr_fix

    install_openslide_ybr_fix()
except Exception:  # noqa: BLE001 - never break interpreter start-up
    pass
