import argparse
import yaml 
import os 
import re
import string
import json
import ast
import subprocess
import pandas as pd
from contextlib import contextmanager
from pathlib import Path
from nemo_text_processing.inverse_text_normalization.inverse_normalize import InverseNormalizer
from tqdm import tqdm
tqdm.pandas()
import logging
logging.getLogger("nemo_text_processing.inverse_text_normalization").setLevel(logging.ERROR)

import dataset_prepare.custom_dataset as ds


@contextmanager
def working_directory(path):
    """Changes working directory and returns to previous on exit (below code moves between repo and dataset dir)."""
    prev_cwd = os.getcwd()
    os.chdir(path)
    try:
        yield
    finally:
        os.chdir(prev_cwd)

def check_primock57(primock_dir, output_dir):
    '''
    check if dataset dir exists, if not download using git-lfs
    '''
    github_path = "https://github.com/babylonhealth/primock57.git"
    if not os.path.exists(primock_dir):
        print(f"PriMock57 dataset not found. Cloning into {primock_dir}...")
        try:
            subprocess.run(["git", "clone", github_path, str(primock_dir)], check=True)
        except subprocess.CalledProcessError as e:
            print(f"Error cloning repository: {e}")
    else:
        print(f"Primock57 dataset already exists at {primock_dir}. Skipping clone.")


def clean_transcript_primock(file_path, lowercase=True, remove_punctuation=True, normalise_numbers=True, remove_hyphen=True, remove_dysfluencies=True):
    if not os.path.exists(file_path):
        return ""
    with open(file_path, 'r') as f:
        content = f.read()
    # process transcript files: regex lfor"Word:" at the start of line, ^[A-Za-z]+:\s* matches 'Doctor: ' or 'Patient: ' in transcript files
    text = re.sub(r'^[A-Za-z]+:\s*', '', content, flags=re.MULTILINE)
    text = text.replace('\n', ' ')
    # normalise labels as pre configs
    text = ds.pre_process_transcript(text, lowercase, remove_punctuation, normalise_numbers, remove_hyphen)
    return text



def format_to_tag(filename):
    '''
    Inconsistent IDs between audio files and metadata, use this function to normalise
    '''
    name = Path(filename).stem
    numbers = re.findall(r'\d+', name)
    if len(numbers) >= 2:
        day_num = numbers[0]
        cons_num = numbers[1].zfill(2) # Turns "1" into "01"
        return f"day{day_num}_consultation{cons_num}"
    return name

def get_clinician_sessions(primock_dir):
    c1_raw = ds.get_file_list('.xlsx', os.path.join(primock_dir, "consultation_checklists", 'Clinician_1'))
    c2_raw = ds.get_file_list('.xlsx', os.path.join(primock_dir, "consultation_checklists", 'Clinician_2'))
    # normalise raw paths into clean tags, e.g. 'day1_consultation01'
    clinician_1_checklist = [format_to_tag(x) for x in c1_raw]
    clinician_2_checklist = [format_to_tag(x) for x in c2_raw]
    return clinician_1_checklist, clinician_2_checklist

def mix_primock_audio(primock_dir, esl_dict):
    data = []
    new_wd = os.path.join(primock_dir, 'scripts')
    # mix patient and clinician audio to a new 'output' dir which will contain the mixed audio files
    with working_directory(new_wd):
        subprocess.run(["bash", f"{new_wd}/mix_audio.sh"], check=True)
        subprocess.run([
                        "python", 
                        f"{new_wd}/textgrid_to_transcript.py", 
                        "--transcript_path", os.path.join(primock_dir, 'transcripts'),
                        "--output_path", os.path.join(primock_dir, 'transcripts_combined')
                    ], check=True)
    audio_dir = os.path.join(primock_dir, "output")
    tg_dir = os.path.join(primock_dir, "transcripts")
    transcript_dir = os.path.join(primock_dir, "transcripts_combined")
    audio_files = ds.get_file_list('.wav', audio_dir,)  # get a list of audio files
    clinician_1_checklist, clinician_2_checklist = get_clinician_sessions(primock_dir)
    for audio_path in sorted(audio_files):
        tag = Path(audio_path).stem
        # NOTE: clinician annotations are not complete in the dataset. Code has been left in incase it is useful.
        if tag in clinician_1_checklist:
            clinician='clinician_1'
        elif tag in clinician_2_checklist:
            clinician='clinician_2'
        else:
            clinician='not found'
        dr_tg = os.path.join(tg_dir, f"{tag}_doctor.TextGrid")
        pt_tg = os.path.join(tg_dir, f"{tag}_patient.TextGrid")
        transcript = os.path.join(transcript_dir, f"{tag}.txt")  # get corresponding transcript file
        if os.path.exists(dr_tg) and os.path.exists(pt_tg) and os.path.exists(transcript):
            print(f"DEBUG: esl_dict type: {type(esl_dict)}")
            print(f"DEBUG: Available keys (first 3): {list(esl_dict.keys())[:3]}")
            print(f"DEBUG: Looking for tag: '{tag}'")
            esl_num = esl_dict[tag][-1]    # esl annotations are added to metadata. Modify the primock_esl.yaml in the repo root as required.
            if esl_num == 1:
                esl = 'esl'
            else:
                esl = 'en'
            data.append({
                "audio": audio_path,
                "doctor_textgrid": dr_tg,
                "patient_textgrid": pt_tg,
                "clinician": clinician,
                "transcript_file": transcript,
                'accent': esl,
            })
        else:
            print(f'Incomplete transcripts for: {audio_path}')
    return pd.DataFrame(data)
	# patient_textgrid


def main(dataset_dir, config_path, dict_path, output_dir):
    # files were annotated as esl or en as this metadata does not exist in the dataset, these labels are included in the below dict and added to  the manifest metadata
    esl_dict = ds.load_yaml(dict_path)
    configs = ds.load_yaml(config_path)
    d_configs = configs['dataset']
    OUT = os.path.join(output_dir, 'datasets')
    os.makedirs(OUT, exist_ok=True)
    primock_dir = os.path.join(dataset_dir,'PriMock57')
    check_primock57(primock_dir, output_dir)
    df = mix_primock_audio(primock_dir, esl_dict)
    print('Pre-processing transcripts...')
    # normalise labels as per configs
    df['label'] = df['transcript_file'].progress_apply(clean_transcript_primock,
                                                       lowercase=d_configs['lowercase'], 
                                                        remove_punctuation=d_configs['remove_punctuation'],
                                                        normalise_numbers=d_configs['normalise_numbers'], 
                                                        remove_hyphen=d_configs['remove_hyphen'],
                                                        remove_dysfluencies=d_configs['remove_dysfluencies']
                                                    )
    Processor = ds.Audio_Processor(df, OUT, 'primock57', batch_size=d_configs['batch_size'])



if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="")
    parser.add_argument("dataset_dir", type=str, help="path where datasets are saved. If the dataset dirs don't exist, they will be saved here") 
    parser.add_argument("--config_path", type=str, default="./configs.yaml", help="where the config.yaml is saved") 
    parser.add_argument("--dict_path", type=str, default="./primock_esl.yaml", help="where the esl .json is saved") 
    parser.add_argument("--output_dir", type=str, help="output directory") 


    args = parser.parse_args()

    main(args.dataset_dir, args.config_path, args.dict_path, args.output_dir)