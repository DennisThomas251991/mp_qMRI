import re
import json
import shutil
from dataclasses import dataclass, field
from pathlib import Path
# functions for general dicom and nifti file operations
from functions.Useful_functions import convert_dicom_to_nifti, combine_echoes
# Philips-specific functions
from functions.Useful_functions import Philips_scaling_correct_MRI_CroGL, extract_scaling_parameters, split_all_echoes
import logging

""" Logging: use the logger from parent/calling script """
logger = logging.getLogger()

@dataclass
class Sequence:
    """
    Class Sequence stores a single sequence with the corresponding
    sequence name, flip_angle, phase, filepath for the complete/combined sequence
    dictionary for echoes with: echo number, filepath to each echo file
    """
    sequence_name: str
    flip_angle: int
    is_phase: bool
    final_file: Path
    echoes: dict[int, Path] = field(default_factory=dict)

class Preprocessing:
    """
    Preprocessing prepares DICOM files from Siemens and Philips MRI scanners
    Converts DICOM to Nifti files and processes Niftis for each sequence
    return files: T1w_mag, T1w_pha, M0w_mag, M0w_pha, B1_1 and B1_2 with ".nii.gz"-file-extension
    """
    def __init__(self, arguments):
        # external vars
        self.arguments = arguments
        self.input_folder = arguments.input_folder
        self.acquisition = arguments.Philips_acquisition_method
        self.mode = arguments.sequence_names
        self.vendor = arguments.Vendor
        self.jip_processing = arguments.jip_processing
        # local class vars
        # self.datasets stores separate entries per sequence with the attributes specified in class "Sequence"
        # key of dict is a composite of sequence number and sequence name
        self.datasets: dict[tuple[int, str], Sequence] = {}
        self.output_folder = Path()

    def setup_output_folder(self):
        """
        take input_folder, creates a new subdirectory "Niftis" as the output_folder for processing files
        """
        input_folder = Path(self.input_folder)
        if not input_folder.exists():
            raise FileNotFoundError(f"Folder not found:", input_folder)
        self.output_folder = Path(input_folder) / "Niftis"
        self.output_folder.mkdir(parents=True, exist_ok=True)
    
    def match_sequence_names(self, file):
        """
        match filename to sequence patterns defined via regex
        matching occurs depending on the parameter sequence_names: {flexible,fixed}
        fixed = new standardized naming scheme mit mpqMRI-prefix
        flexible = non-standardized naming scheme for previously acquired sequences
        additionally, handling of Philips-specific acquisition-method using combined FA (Flip angle)
        matches one or two flip angles, echo number, is/is not a phase file and flip angle identifier (fa_idx)
        :param file: filename for matching with regex patterns
        :return: dictionary with groups: fa1, fa2, echo_nr, is_phase and fa_idx or trigger_time
                                        (groups fa2, echo_nr, is_phase, fa_idx and trigger_time are optional)
        """
        if self.mode == "fixed":
            if self.vendor == "Philips" and self.acquisition=="Combined_FA_acquisition":
                # fixed naming scheme, Philips with combined FA - expects filenames:
                # mpqMRI_B1_FA45_FA90_<additional-info>_1_echo.nii (the ".nii" at the end for b1 is due to issues with greedy regex not matching <fa_idx>_echo)
                # mpqMRI_mGRE_FA32_FA05_<additional-info>_e<1-6>_<ph>_<1-2>_echo
                # additional-info = irrelevant information for preprocessing
                # _e<1-6> (number between 1 and 6) identifies the echo number of the sequence
                # <ph> is optional phase identification
                # <1-2>_echo is the flip angle identifier, created during split_combined_fa_echoes. 1_echo = information for the first Flip angle, _2_echo = info for 2nd FA
                pattern_b1 = re.compile(r"mpqMRI_B1_FA(?P<fa1>45)"
                                        r"_FA(?P<fa2>90).*?"
                                        r"_(?P<seq_nr>\d{1,4})"
                                        r"(?P<is_phase>_ph)?"
                                        r"((_(?P<fa_idx>[1-2])_echo)|(?P<trigger_time>_t\d{1,7}))?\.nii")
                pattern_mgre = re.compile(r"mpqMRI_mGRE_FA(?P<fa1>32)"
                                          r"_FA(?P<fa2>05).*"
                                          r"_(?P<seq_nr>\d{1,4})"
                                          r"(_e(?P<echo_nr>[1-6]))"
                                          r"(?P<is_phase>_ph)?"
                                          r"((_(?P<fa_idx>[1-2])_echo)|(?P<trigger_time>_t\d{1,7}))?")
            else:
                # fixed naming scheme, Siemens or Philips separate FA - expects filenames:
                # mpqMRI_B1_FA45, mpqMRI_FA90
                # mpqMRI_mGRE_FA32_<info>_e<1-6>_<ph>, mpqMRI_mGRE_FA05_<info>_e<1-6>_<ph>
                pattern_b1 = re.compile(r"mpqMRI_B1_FA(?P<fa1>45|90).*?"
                                        r"_(?P<seq_nr>\d{1,4})"
                                        r"(?P<is_phase>_ph)?\.nii$")
                pattern_mgre = re.compile(r"mpqMRI_mGRE_FA(?P<fa1>32|05).*?"
                                          r"_(?P<seq_nr>\d{1,4})"
                                          r"_e(?P<echo_nr>[1-6])"
                                          r"(?P<is_phase>_ph)?")
        else:
            if self.vendor == "Philips" and self.acquisition=="Combined_FA_acquisition":
                # flexible naming scheme, Philips combined FA - expects filenames:
                # matches FA_ (with/without underscore) and 05 (with/without leading 0), 32, 45 or 90
                # with exactly 2 FA in one filename and optional echo number, phase and flip angle identifier
                pattern_b1 = re.compile(r"FA_?(?P<fa1>45|90)_(FA)?"
                                        r"_?(?P<fa2>45|90).*?"
                                        r"_(?P<seq_nr>\d{1,4})"
                                        r"(?P<is_phase>_ph)?"
                                        r"((_(?P<fa_idx>[1-2])_echo)|(?P<trigger_time>_t\d{1,7}))?\.nii")
                pattern_mgre = re.compile(r"FA_?(?P<fa1>32|0?5)"
                                          r"_(FA)?_?(?P<fa2>32|0?5).*"
                                          r"_(?P<seq_nr>\d{1,4})"
                                          r"(_e(?P<echo_nr>[1-6]))"
                                          r"(?P<is_phase>_ph)?"
                                          r"((_(?P<fa_idx>[1-2])_echo)|(?P<trigger_time>_t\d{1,7}))?")
            else:
                # flexible naming scheme, Siemens or Philips separate acquisition - expects filenames:
                # matches patterns: FA_45, FA45, FA_90, FA90
                # FA_05, FA_5, FA05, FA5, FA_32, FA32
                pattern_b1 = re.compile(r"(FA_?)?(?P<fa1>45|90)(deg)?.*?"
                                        r"_(?P<seq_nr>\d{1,4})"
                                        r"(?P<is_phase>_ph)?\.nii$")
                pattern_mgre = re.compile(r"FA_?(?P<fa1>0?5|32).*"
                                          r"_(?P<seq_nr>\d{1,4})"
                                          r"_e(?P<echo_nr>[1-6])"
                                          r"(?P<is_phase>_ph)?")

        # iterate over both mgre and b1 patterns, return the first match
        for pattern in (pattern_mgre, pattern_b1):
            match = pattern.search(str(file.stem))
            if match is not None:
                logger.debug(match.groupdict())
                return match
        return None

    def classify_dataset(self, flip_angle, is_phase):
        """
        classify a dataset through a combination of flip angle and phase/magnitude
        :param flip_angle:
        :param is_phase:
        :return: string with sequence name
        """
        match flip_angle:
            case 32:
                return "T1w_pha" if is_phase else "T1w_mag"
            case 5:
                return "M0w_pha" if is_phase else "M0w_mag"
            case 45:
                return "B1_1_pha" if is_phase else "B1_1"
            case 90:
                return "B1_2_pha" if is_phase else "B1_2"
            case _:
                raise ValueError("Unable to classify dataset: flip angle is not 5, 32, 45 or 90")

    def add_sequence(self, sequence_name, file, flip_angle, is_phase, echo_nr, seq_nr):
        """
        add a new sequence to datasets
        :param sequence_name:
        :param file: filepath to be added to the dataset
        :param flip_angle:
        :param is_phase:
        :param echo_nr: echo number within a sequence
        :param seq_nr: sequence number
        """
        key = (seq_nr, sequence_name)
        if key not in self.datasets:
            self.datasets[key] = Sequence(
                sequence_name=sequence_name,
                flip_angle=flip_angle,
                is_phase=is_phase,
                final_file=Path()
            )
            logger.debug(f"Adding Sequence: {sequence_name} with sequence number: {seq_nr}")
        # add echo to sequence
        self.datasets[key].echoes[echo_nr] = Path(self.output_folder, file)

    def parse_sequences(self):
        """
        parse .nii.gz files based on the file name
        """
        for file in self.output_folder.glob("*.nii.gz"):
            match = self.match_sequence_names(file)
            if not match:
                logger.debug(f"NOT MATCHED {file}")
                continue
            logger.debug(f"MATCHED {file}")

            is_phase = bool(match.group("is_phase"))
            sequence_nr = int(match.group("seq_nr"))
            # exception handling: B1 files do not contain an echo number
            try:
                echo_nr = match.group("echo_nr")
            except IndexError:
                echo_nr = 1
            echo_nr = int(echo_nr) if echo_nr is not None else 1

            if self.vendor == "Philips" and self.acquisition == "Combined_FA_acquisition":
                if self.jip_processing:
                    # data sets are anonymized after being uploaded to the JIP
                    # this causes dcm2niix to split combined FA NIfTIs into one with and one without a
                    # trigger time "_t<number>" suffix
                    # this _t suffix is used here as an alternative to the flip angle identifier (fa_idx)
                    # files without a trigger time suffix contain data for the first flip angle
                    # files with a trigger time suffix contain data for the second flip angle
                    if match.group("trigger_time") is None:
                        flip_angle = int(match.group("fa1"))
                    else:
                        flip_angle = int(match.group("fa2"))
                else:
                    if match.group("fa_idx") is None:
                        # Skip file if it does not contain an FA identifier
                        logger.debug("SKIPPING FILE, fa_idx is none")
                        continue
                    # fa_idx is the flip angle identifier: files with fa_idx==1 contain data for the first flip angle
                    #   files with fa_idx==2 contain data for the second flip angle
                    fa_idx = int(match.group("fa_idx"))
                    if fa_idx == 1:
                        flip_angle = int(match.group("fa1"))
                    elif fa_idx == 2:
                        flip_angle = int(match.group("fa2"))
                    else:
                        raise ValueError("Flip angle identifier (fa_idx) is not one of {1,2}.")
            else:
                flip_angle = int(match.group("fa1"))

            sequence_name = self.classify_dataset(flip_angle, is_phase)
            self.add_sequence(sequence_name, file, flip_angle, is_phase, echo_nr, sequence_nr)
            logger.debug(f"Added file to dataset: {file}")

    def combine_echoes(self):
        """
        combine echo files into a single file and sets that combined file as the final file
            in filepath for each sequence
        if there are no multiple echoes for a sequence (e.g. B1),
            it sets the single echo file as the final file in filepath
        """
        for key, sequence in self.datasets.items():
            number_of_echoes = len(sequence.echoes.keys())
            # only combine if sequence has multiple echoes (e.g. T1w or M0w)
            if number_of_echoes > 1:
                # combine_echoes() requires specific naming convention for each echo file with "se<echonumber>_path"
                echoes_dict = {
                    f"se{i+1}_path": path
                    # note for sorted()-operation: dicts are by default sorted in python3,
                    # sorting here as well is just for additional safety
                    for i, (nr, path) in enumerate(sorted(sequence.echoes.items()))
                }
                # combine multiple echoes into a single file
                combined_file = combine_echoes(echoes_dict, number_of_echoes, sequence.sequence_name)
                self.datasets[key].final_file = combined_file
            else:
                # set the first and only echo as the file path for the whole sequence
                self.datasets[key].final_file = sequence.echoes[1]
            logger.debug(f"Post-Combine: {self.datasets}")
    
    def split_combined_fa_echoes(self):
        """
        read in the content of the output directory for files with nii.gz file-extension
        check if the filename fits a pattern to only manipulate files that this pipeline is intended to manipulate
        split a single sequence with multiple flip angles into 2 files with a single flip angle per file
        """
        for file in self.output_folder.glob("*.nii.gz"):
            # only manipulate files that fit the sequence patterns
            if not self.match_sequence_names(file):
                logger.debug(f"split combined fa echoes: Not matched {file}")
                continue
            logger.debug(f"Splitting echoes for: {file.name}")
            split_all_echoes(file)
    
    def rescale_philips(self):
        """
        rescale philips files containing magnitude data
        """
        logger.info("Rescaling Philips Niftis")
        for key, sequence in self.datasets.items():
            # rescaling only needs to be done on just one echo file for each sequence
            # get first echo per sequence
            first_echo_nii = next(iter(sequence.echoes.values()))
            # remove .nii.gz, only get the stem of the file name
            # the .json file has the same stem as the corresponding .nii.gz file
            first_echo_json = str(first_echo_nii).replace(".nii.gz", ".json")

            if sequence.is_phase:
                logger.debug(f"{sequence.sequence_name} is phase: skipping...")
                continue
            
            try:
                rescale_slope, rescale_intercept, scale_slope = extract_scaling_parameters(first_echo_json)
                Philips_scaling_correct_MRI_CroGL(
                    sequence.final_file,
                    rescale_slope,
                    rescale_intercept,
                    scale_slope
                )
                corrected_file = str(sequence.final_file).replace(".nii.gz", "_scaling_CORR.nii.gz")
                logger.info(f"Scaling correction applied: {corrected_file}")
                self.datasets[key].final_file = corrected_file
            except Exception as e:
                logger.error(f"Error processing {sequence.final_file} {e}")
    
    def finalize_files(self):
        """
        rename files based on the sequence names, remove files created during conversion
         and move files to corresponding folders.
        """
        final_files = []
        for key, sequence in self.datasets.items():
            filepath = Path(sequence.final_file)
            new_name = sequence.sequence_name+".nii.gz"
            new_path = filepath.with_name(new_name)
            filepath.rename(new_path)
            self.datasets[key].final_file = new_path
            logger.info(f"Saved {filepath} as {new_name}")
            final_files.append(new_name)

        # clean up
        logger.info(f"Removing DICOM2Nifti files")
        original_niftis = self.output_folder / "original_niftis"
        original_niftis.mkdir(parents=True, exist_ok=True)
        # sort files in corresponding folders: original_niftis, intermediate_files and Final_qMRI_maps
        for file in self.output_folder.glob("*"):
            if file.is_dir(): continue
            new_file = original_niftis / file.name
            if self.match_sequence_names(file) or file.name.endswith(".json"):
                logger.debug(f"Deleting {file}")
                file.unlink(missing_ok=True)
            elif file.name in final_files:
                logger.debug(f"Copy {file} to {new_file}")
                shutil.copy(file, new_file)
            elif file.name in ["pipeline_log.log", "info.txt"]:
                continue
            else:
                logger.debug(f"Move non-mpqMRI sequence {file} to {new_file}")
                shutil.move(file, new_file)

    def deduplicate_sequences(self):
        """
        if multiple sequence numbers were parsed for the same sequence_name
            keep only the dataset with the lowest sequence_nr and discard the others
        """
        best_key_by_name: dict[str, tuple[int, str]] = {}
        for key, sequence in self.datasets.items():
            name = sequence.sequence_name
            seq_nr = key[0]
            if name not in best_key_by_name or seq_nr < best_key_by_name[name][0]:
                best_key_by_name[name] = key

        keep_keys = set(best_key_by_name.values())
        for key in list(self.datasets.keys()):
            if key not in keep_keys:
                logger.info(
                    f"Discarding duplicate sequence '{self.datasets[key].sequence_name}' "
                    f"with key {key} (keeping lowest sequence_nr)"
                )
                del self.datasets[key]

    def save_metadata(self):
        """
        save metadata from a json-file created during dicom2nifti conversion
        uses metadata from any of the .json files for the FA32 flip angle. this only works under the assumption
        that data is from a single patient, i.e. the metadata is identical for all files used in a single run.
        """
        self.info_file = Path(self.output_folder, "info.txt")
        json_file = next(self.output_folder.glob("*FA*32*.json"), None)
        if json_file is not None:
            with open(json_file, "r") as src, open(self.info_file, "a") as dst:
                data = json.load(src)
                dst.write("========================\n")
                dst.write("METADATA\n")
                dst.write("========================\n")
                json.dump(data, dst, indent=2)
                dst.write("\n")


    def run(self):
        """
        main method of Preprocessing class
        run in series:
            - converting dicom to Nifti
            - splits combined fa_echoes if called with parameters philips and combined FA
            - parses file names to fit a specific sequence name
            - combines multiple echo files into a single final file
            - rescales files if called with parameters philips and single FA acquisition
            - finalizes content of the output folder
        """
        logger.info("Starting Preprocessing...")
        self.setup_output_folder()

        # DICOM to nifti conversion
        convert_dicom_to_nifti(self.input_folder, self.output_folder)
        logger.info("Converted DICOMs")

        self.save_metadata()

        # split multiple FA echoes only if philips is run with combined acquisition
        if (self.vendor == "Philips"
                and self.acquisition == "Combined_FA_acquisition"
                and not self.jip_processing):
            self.split_combined_fa_echoes()
            logger.info("Completed splitting echoes")

        # parse files and group by sequence
        self.parse_sequences()
        logger.info("Completed parsing sequences")
        if len(self.datasets) == 0:
            raise ValueError("No datasets found during parsing of filenames.")

        # remove duplicate sequences (i.e. T1 with sequence Nr. 3 and T1 with sequence nr. 4)
        self.deduplicate_sequences()
        logger.info("Completed deduplicating sequences")

        # combine echoes of one sequence into a single nifti file
        self.combine_echoes()
        logger.info("Completed combining echoes")

        # apply rescaling only if philips is run with separate acquisition
        if self.vendor == "Philips" and not (self.acquisition == "Combined_FA_acquisition"):
            self.rescale_philips()

        # rename files and clean up files created during DICOM to Nifti conversion
        self.finalize_files()

        logger.info("Completed Preprocessing")
