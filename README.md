# README.md
# Frankfurt mpqMRI (multi-parametric Quantitative MRI) Pipeline

This repository provides the docker container for post-processing of multi-parametric quantitative MRI (mpqMRI) data, including B1, T1, T2*, H2O, and QSM mapping.

## Authors

- Dennis C. Thomas
  Neuroradiology Research Group, Co-BIC, University Hospital Frankfurt
- Mariem Ghazouani
  Neuroradiology Research Group, Co-BIC, University Hospital Frankfurt
- Alex Usoskin
  Neuroradiology Research Group, Co-BIC, University Hospital Frankfurt

## Citation

If you use these codes, please cite:

Dennis C Thomas, Ralf Deichmann, Ulrike Nöth, Christian Langkammer, Mónica Ferreira, Rejane Golbach, Elke Hattingen, Katharina J Wenger,  
"A fast protocol for multi-center, multi-parametric quantitative MRI studies in brain tumor patients using vendor sequences,"  
Neuro-Oncology Advances, 2024;, vdae117, [https://doi.org/10.1093/noajnl/vdae117](https://doi.org/10.1093/noajnl/vdae117)

If QSM mapping is also used, please also cite:

The QSM mapping code is based on the Graz TGV QSM Algorithm:  
Langkammer, C; Bredies, K; Poser, BA; Barth, M; Reishofer, G; Fan, AP; Bilgic, B; Fazekas, F; Mainero; C; Ropele, S  
"Fast Quantitative Susceptibility Mapping using 3D EPI and Total Generalized Variation."  
Neuroimage. 2015 May 1;111:622-30. [doi:10.1016/j.neuroimage.2015.02.041](https://doi.org/10.1016/j.neuroimage.2015.02.041)

## Getting Started

### Prerequisites

- Docker Desktop: [https://www.docker.com/products/docker-desktop/](https://www.docker.com/products/docker-desktop/)
- Git

### Clone the current repository

Open a terminal, navigate to a desired folder and run:

```
git clone https://github.com/DennisThomas251991/mp_qMRI.git
```
### How to Build the Docker Image (Approx time required to build: 20 min) (THIS NEEDS TO BE DONE only once in a Computer)

Open a terminal and naviagate to the folder containing your Dockerfile (the "mp_qMRI/mpqmri" folder). Then type:

```
docker build -t mpqmri-pipeline .
```

### Input Folder Structure

- Place your DICOM or NIfTI files in a folder (e.g., `/path/to/input`).
- For DICOM, the script will convert to NIfTI automatically.

### Input Requirements

If your input data is **DICOM**, simply place all DICOM files in the input folder. The pipeline will convert them to NIfTI and organize them automatically. It is important to note that in the DICOMS, the code expects only:

    one Flip_angle = 32deg (Mag and Phase), 
    one Flip_angle = 05deg (Mag and Phase), 
    one Flip_angle = 45deg (Mag), 
    one Flip_angle = 90deg (Mag)

If there are more replicas of the same sequence, the code might either use the wrong files or throw an error

If your input data is **NIfTI**, the following files must be present in your input folder, with these exact names (either `.nii` or `.nii.gz`):

    M0w_mag.nii / M0w_mag.nii.gz
    T1w_mag.nii / T1w_mag.nii.gz
    M0w_pha.nii / M0w_pha.nii.gz
    T1w_pha.nii / T1w_pha.nii.gz
    B1_1.nii   / B1_1.nii.gz
    B1_2.nii   / B1_2.nii.gz

**All six files are required.**  
If any are missing or named differently, the pipeline will stop with an error.

Place these files directly in your input folder (not in subfolders).

---

For DICOM input, no specific filenames are required.

For NIfTI input, filenames must match exactly as above.

### How to Run the Pipeline (Approx time required to run the pipeline: 8 min without QSM, 16 min with QSM)

Replace `/path/to/input` with your actual data folder. Run:

```
docker run -it --rm -v "/path/to/input:/data" mpqmri-pipeline --input-folder /data --interactive
```

### Interactive Mode

- The script will prompt you to change parameters if you wish.
- Press ENTER to accept defaults or type new values.

You can add other arguments as needed, e.g.:

```
docker run -it --rm -v /path/to/input:/data mpqmri-pipeline --input-folder /data --Vendor Siemens --B1_mapping_method "Fast EPI" --interactive
```

### Command-Line Arguments

- --input-folder (required): Path to the input folder containing files to be processed.
- --Input_data_type: Input data type: 'DICOM' (default) or 'Nifti'.
- --Vendor: 'Siemens' (default) or 'Philips'.
- --Philips_acquisition_method: 'Combined FA acquisition' (default) or 'Separate FA acquisition'.
- --Bias_field_corr_method: Bias Field correction method 'SPM' (default) or 'FSL'.
- --FA1, --FA2: Flip angles (default 5, 32).
- --TR1, --TR2: Repetition times in ms (default 30, 30).
- --nTE: Number of echo times to be used for T1-Mapping (default 2).
- --x0: x0 value in ms (default 1000).
- --phantom: Use phantom (default False)
- --masking: Apply masking (Default: True)
- --b1plus_mapping: Perform B1+ mapping (Default: True)
- --corr_for_imperfect_spoiling: Correct for imperfect spoiling (Default: True)
- --Phantom_mask_threshold_B1mapping, --Phantom_mask_threshold_T1mapping: Thresholds for B1 and T1 mapping phantom masks(default 100).
- --spoil_increment: Spoil increment (default 50).
- --slices: Slices (default all).
- --echotimes: Echo times in ms (default [3.2, 7.7, 12.2, 16.7, 21.2, 25.7]).
- --QSM_average_echoes_qsm: Echoes for QSM averaging (default [3, 4, 5, 6]).
- --coregister_mGREs: Coregister mGREs: True/False (default False).
- --B1map_orientation: Orientation of the B1 map: 'Sag' or 'Tra' (default 'Tra').
- --complex_interpolation: Use complex interpolation: True/False (default False).
- --B1_mapping_method: B1 mapping method: 'Fast EPI' (default) or 'Volz 2010'.
- --QSM_mapping: Perform QSM mapping (QSM is only performed if Phantom is False): True/False (default False).
- --sequence_names: use legacy (sequence_names=flexible) or the new standardized (sequence_names=fixed) naming scheme during Preprocessing
- --jip_processing: Flag has to be set to true when running the container in JIP
- --b1_epi_echotime: Change echo time (in ms) for B1 EPIs. If not provided, vendor-defaults are used.
- --skullstrip_all_final_and_interm_files: Skullstrip all files in the Final_qMRI_maps and intermediate_files folders for anonymization. Does not skullstrip files in the folder original_niftis
- --help: Show this help message and exit

### **Outputs**  
   - Final quantitative maps are saved in `Final_qMRI_maps` inside the output folder.
   - Intermediate files are moved to `intermediate_files`.
   - `info.txt` logs the arguments used when starting the container, metadata from a nifti file and the description of the files in `Final_qMRI_maps`
   - `original_niftis` contains the unchanged niftis that were either already provided or generated by dcm2niix

---

**Note:**  
- The pipeline uses FSL, SPM, and the Graz TGV QSM algorithm.  
