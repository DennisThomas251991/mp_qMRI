import os
import sys
import glob
import shutil
import subprocess
import pydicom
from pathlib import Path
from script_run import main

''' 
    Wrapper script for adjusting data and passing on the arguments provided by kaapana to the main script
'''

def move_series(workflow_dir, operator_out_dir, operator_in_dirs):
    '''
        iterate over all series folders, copy all files to a central directory as required by script_run.py
        :param workflow_dir: path to the workflow directory in kaapana
        :param operator_out_dir: path to the operator output (output folder) directory in kaapana
        :param operator_in_dirs: list of operator input folder names (relative to a series folder) to collect DICOMs from
    '''
    series_folders = sorted([f for f in glob.glob(os.path.join("/", os.environ["WORKFLOW_DIR"], os.environ["BATCH_NAME"], "*"))])
    print("Moving all series to workflow folder")
    for series_folder in series_folders:
        output_path = Path(series_folder, operator_out_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        for operator_in_dir in operator_in_dirs:
            input_path = Path(series_folder, operator_in_dir)
            # Recursive glob: GetRefSeriesOperator nests each downloaded series in its own
            # <series_uid>/ subfolder, GetInputOperator puts the .dcm files directly into
            # the folder. A flat "*" glob would return directories and shutil.copy would fail.
            # Files are named <SOPInstanceUID>.dcm by kaapana, so copying several batch
            # elements of the same patient into one flat folder overwrites duplicates
            # instead of doubling them.
            files = sorted(glob.glob(os.path.join(input_path, "**", "*.dcm"), recursive=True))
            for file in files:
                shutil.copy(file, workflow_dir)

def decompress_dcm(workflow_dir):
    '''
        file conversion because kaapana compresses DICOM files internally,
        direct conversion of compressed files does not work via dcm2niix

        :param workflow_dir: path to the workflow directory in kaapana
    '''

    file_list = os.listdir(workflow_dir)
    print("Decompressing DICOM files")
    for i, filename in enumerate(file_list):
        input_file = Path(workflow_dir) / filename
        output_file = Path(workflow_dir) / f"{i}.dcm"
        subprocess.run(['gdcmconv', '--debug', '-w', str(input_file), str(output_file)], capture_output=True,text=True)
        input_file.unlink(missing_ok=True)

def add_arg(argv, env_name, cli_name, is_list=False):
    '''
        add argument and value provided by the kaapana UI to the argument list for the main script

        :param argv: argument list that will be passed to the main script
        :param env_name: name of argument as passed from kaapana
        :param cli_name: name of argument in the main script
        :param is_list: list of values (e.g. int)
    '''
    value = os.environ[env_name]

    if not value:
        return

    # add argument name to argv
    argv.append(cli_name)

    # add argument value to argv
    if is_list:
        # since kaapana can't handle complex datatypes, the WebUI uses a String for echo times and qsm echoes to store multiple float/int values
        # while the main script_run.py expects a list instead of a single string
        # => for variables that call add_arg with is_list=True, split the string at each comma and then add them to argv
        argv.extend(v.strip() for v in value.split(","))
    else:
        argv.append(value)

def add_flag(argv, env_name, cli_name):
    '''
        only add flag as argument if set to True in kaapana UI
        has to be handled separately from non-flag arguments, since "--flag False" gets interpreted as True
        because the flag is set regardless of what value follows after the flag name

        :param argv: argument list that will be passed to the main script
        :param env_name: name of argument as passed from kaapana
        :param cli_name: name of argument in the main script
    '''

    value = os.environ[env_name]
    if value == 'True':
        argv.append(cli_name)
        argv.append(value)


def build_args(workflow_dir):
    '''
        build the argument list for passing on to the main script
        when uncommenting/adding arguments: make sure to add that argument to the ui_forms in the DAG file

        :param workflow_dir: path to the workflow directory in kaapana
    '''
    #
    argv = ["script_run.py"]
    argv.extend(["--input-folder", str(workflow_dir)])
    #add_arg(argv, "INPUT_DATA_TYPE", "--Input_data_type")
    add_arg(argv, "VENDOR", "--Vendor")
    add_arg(argv, "PHILIPS_ACQUISITION_METHOD", "--Philips_acquisition_method")
    add_arg(argv, "SEQUENCE_NAMES", "--sequence_names")
    #add_arg(argv, "BIAS_FIELD_CORR_METHOD","--Bias_field_corr_method")
    #add_arg(argv, "FA1", "--FA1")
    #add_arg(argv, "FA2", "--FA2")
    add_arg(argv, "TR1", "--TR1")
    add_arg(argv, "TR2", "--TR2")
    #add_arg(argv, "NTE", "--nTE")
    #add_arg(argv, "X0", "--x0")
    #add_arg(argv, "PHANTOM_MASK_THRESHOLD_B1MAPPING", "--Phantom_mask_threshold_B1mapping")
    #add_arg(argv, "PHANTOM_MASK_THRESHOLD_T1MAPPING", "--Phantom_mask_threshold_T1mapping")
    add_arg(argv, "SPOIL_INCREMENT", "--spoil_increment")
    add_arg(argv, "ECHOTIMES", "--echotimes", is_list=True)
    add_arg(argv, "QSM_AVERAGE_ECHOES_QSM", "--QSM_average_echoes_qsm", is_list=True)
    #add_arg(argv, "SLICES", "--slices")
    add_arg(argv, "B1MAP_ORIENTATION", "--B1map_orientation")
    add_arg(argv, "SIGN_GRADIENT", "--sign_gradient")
    add_arg(argv, "PHASE_DIR", "--phase_dir")
    add_arg(argv, "WATER_EXCITATION_TYPE", "--water_excitation_type")
    #add_arg(argv, "B1_MAPPING_METHOD", "--B1_mapping_method")
    add_flag(argv, "COREGISTER_MGRES", "--coregister_mGREs")
    add_flag(argv, "PHANTOM", "--phantom")
    #add_flag(argv, "MASKING", "--masking")
    #add_flag(argv, "B1PLUS_MAPPING", "--b1plus_mapping")
    #add_flag(argv, "CORR_FOR_IMPERFECT_SPOILING", "--corr_for_imperfect_spoiling")
    add_flag(argv, "COMPLEX_INTERPOLATION", "--complex_interpolation")
    add_flag(argv, "QSM_MAPPING", "--QSM_mapping")
    add_flag(argv, "B1_EPI_ECHOTIME", "--b1_epi_echotime")
    add_flag(argv, "JIP_PROCESSING", "--jip_processing")
    return argv

def check_patient_id():
    '''
        Check every DICOM for identical patient

        :return: patient name from DICOM metadata
    '''
    pattern = os.path.join(
        "/", os.environ["WORKFLOW_DIR"], os.environ["BATCH_NAME"], "**", "*.dcm"
    )
    files = glob.iglob(pattern, recursive=True)

    reference_id = None
    reference_file = None
    patient_name = None

    for f in files:
        ds = pydicom.dcmread(f, stop_before_pixels=True)
        patient_id = getattr(ds, "PatientID", None)
        patient_name = getattr(ds, "PatientName", None)

        if reference_id is None:
            reference_id = patient_id
            reference_file = f
        elif patient_id != reference_id:
            raise ValueError(
                f"Inconsistent PatientID found!\n"
                f"reference id {reference_id} in {reference_file}:\n"
                f"is not the same as {patient_id} in {f}."
            )
    return str(patient_name)

if __name__ == "__main__":
    '''
        check if container is started by kaapana
        one of the variables kaapana sets is DAG_ID, you could equally check for any other kaapana-related variable
        if DAG_ID is not set => container is run directly via CLI, bypassing the wrapper script
    '''

    if "DAG_ID" in os.environ:
        print("Assuming container is started via kaapana")

        # get environment variables set by kaapana
        operator_in_dir = os.environ["OPERATOR_IN_DIR"]

        patient_name = check_patient_id()
        workflow_dir = Path(os.environ["WORKFLOW_DIR"], "mpqmri", patient_name)
        workflow_dir.mkdir(parents=True, exist_ok=True)

        operator_out_dir = os.environ["OPERATOR_OUT_DIR"]

        # kaapana stores every .dcm in a separate folder, the main script requires all DICOMs in a single folder
        # move the contents of all sequences into one central folder for processing.
        # OPERATOR_IN_DIR is the GetRefSeriesOperator output (all other series of the patient);
        # the selected series itself is skipped by that operator and only exists in
        # GetInputOperator's output folder, whose name the DAG passes as ORIG_SERIES_IN_DIR.
        operator_in_dirs = [operator_in_dir]
        orig_series_in_dir = os.environ.get("ORIG_SERIES_IN_DIR")
        if orig_series_in_dir:
            operator_in_dirs.append(orig_series_in_dir)
        move_series(workflow_dir, operator_out_dir, operator_in_dirs)

        # kaapana compresses dcm files internally, have to be decompressed before dcm2niix is run
        decompress_dcm(workflow_dir)

        # build argument list from kaapana environment variables for passing on to the main script
        sys.argv = build_args(workflow_dir)

    else:
        print("Kaapana environment variables not set. Assuming container is run directly through docker.")
    # run main() from script_run.py
    main()

