import re
import unicodedata
import numpy as np
import pandas as pd
from collections import Counter , defaultdict
from evaluation.metrics import COUNT_KEYS , OP_CORRECT , OP_DELETION , OP_INSERTION , OP_SUBSTITUTION , Alignment , align_sequences , error_rate

FILLER_WORDS = {"e" , "ee" , "eee" , "eeee" , "eh" , "em" , "emm" , "ehm" , "hm" , "hmm" , "mm" , "mmm" , "um" , "uh" , "anu"}
NEAR_MISS_THRESHOLD = 0.6
FACTORS = ["speaker_id" , "kelompok" , "dialek" , "dialect_seen" , "gender" , "quality" , "environment" , "clipping_note" , "speaking_rate"]

def orthographic_key(word : str) -> str :
    key = "".join(char for (char) in (unicodedata.normalize("NFD" , word)) if (unicodedata.category(char) != "Mn"))
    key = key.replace("'" , "").replace("dh" , "d").replace("th" , "t")
    return re.sub(r"(.)\1+" , r"\1" , key).replace("o" , "a")

def char_similarity(first : str , second : str) -> float :
    longest = max(len(first) , len(second) , 1)
    return 1.0 - align_sequences(list(first) , list(second)).errors / longest

def classify_substitution(ref_word : str , hyp_word : str) -> str :
    if (orthographic_key(ref_word) == orthographic_key(hyp_word)) :
        return "variasi_ejaan"
    if (char_similarity(ref_word , hyp_word) >= NEAR_MISS_THRESHOLD) :
        return "mirip_bunyi"
    return "berbeda"

def frequency_bucket(train_count : int) -> str :
    if (train_count == 0) :
        return "1. OOV (0x di train)"
    if (train_count <= 2) :
        return "2. jarang (1-2x)"
    if (train_count <= 9) :
        return "3. sedang (3-9x)"
    return "4. sering (>=10x)"

def word_error_table(alignments : list[Alignment] , train_counts : Counter) -> pd.DataFrame :
    stats = defaultdict(lambda : {"n_ref" : 0 , "hits" : 0 , "sub" : 0 , "del" : 0})
    replaced_by = defaultdict(Counter)
    for (alignment) in (alignments) :
        for (op , ref_token , hyp_token) in (alignment.ops) :
            if (op == OP_INSERTION) :
                continue
            stats[ref_token]["n_ref"] += 1
            if (op == OP_CORRECT) :
                stats[ref_token]["hits"] += 1
            elif (op == OP_SUBSTITUTION) :
                stats[ref_token]["sub"] += 1
                replaced_by[ref_token][hyp_token] += 1
            else :
                stats[ref_token]["del"] += 1
    rows = []
    for (word , item) in (stats.items()) :
        top = replaced_by[word].most_common(1)
        rows.append({
            "word" : word ,
            **item ,
            "errors" : item["sub"] + item["del"] ,
            "error_rate" : (item["sub"] + item["del"]) / item["n_ref"] ,
            "most_common_substitute" : top[0][0] if (top) else "" ,
            "train_count" : int(train_counts.get(word , 0)) ,
            "freq_bucket" : frequency_bucket(int(train_counts.get(word , 0))) ,
            "token_type" : "filler" if (word in FILLER_WORDS) else "kata isi" ,
        })
    frame = pd.DataFrame(rows , columns = ["word" , "n_ref" , "hits" , "sub" , "del" , "errors" , "error_rate" , "most_common_substitute" , "train_count" , "freq_bucket" , "token_type"])
    return frame.sort_values(["errors" , "n_ref" , "word"] , ascending = [False , False , True] , kind = "stable").reset_index(drop = True)

def substitution_table(alignments : list[Alignment]) -> pd.DataFrame :
    pairs = Counter((ref_token , hyp_token) for (alignment) in (alignments) for (op , ref_token , hyp_token) in (alignment.ops) if (op == OP_SUBSTITUTION))
    rows = [{"type" : classify_substitution(reference , prediction) , "reference" : reference , "prediction" : prediction , "count" : count} for ((reference , prediction) , count) in (pairs.most_common())]
    return pd.DataFrame(rows , columns = ["type" , "reference" , "prediction" , "count"])

def token_group_table(word_table : pd.DataFrame , column : str) -> pd.DataFrame :
    grouped = word_table.groupby(column).agg(n_words = ("word" , "size") , n_tokens = ("n_ref" , "sum") , hits = ("hits" , "sum")).reset_index()
    grouped["error_rate"] = 1 - grouped["hits"] / grouped["n_tokens"]
    return grouped

def word_boundary_errors(alignments : list[Alignment]) -> pd.DataFrame :
    cases = Counter()
    for (alignment) in (alignments) :
        for (first , second) in (zip(alignment.ops , alignment.ops[1 :])) :
            kinds = (first[0] , second[0])
            if ((kinds == (OP_SUBSTITUTION , OP_INSERTION)) and (first[1] == first[2] + second[2])) :
                cases[("pemisahan" , first[1] , f"{first[2]} {second[2]}")] += 1
            elif ((kinds == (OP_INSERTION , OP_SUBSTITUTION)) and (second[1] == first[2] + second[2])) :
                cases[("pemisahan" , second[1] , f"{first[2]} {second[2]}")] += 1
            elif ((kinds == (OP_SUBSTITUTION , OP_DELETION)) and (first[2] == first[1] + second[1])) :
                cases[("penggabungan" , f"{first[1]} {second[1]}" , first[2])] += 1
            elif ((kinds == (OP_DELETION , OP_SUBSTITUTION)) and (second[2] == first[1] + second[1])) :
                cases[("penggabungan" , f"{first[1]} {second[1]}" , second[2])] += 1
    rows = [{"type" : kind , "reference" : reference , "prediction" : prediction , "count" : count} for ((kind , reference , prediction) , count) in (cases.most_common())]
    return pd.DataFrame(rows , columns = ["type" , "reference" , "prediction" , "count"])

def add_derived_factors(frame : pd.DataFrame , train_dialects : set[str]) -> pd.DataFrame :
    frame = frame.copy()
    if ("dialek" in frame.columns) :
        frame["dialect_seen"] = np.where(frame["dialek"].astype(str).isin(train_dialects) , "ada di train" , "tidak ada di train (unseen)")
    if ("quality" in frame.columns) :
        frame["quality"] = frame["quality"].astype(str).str.strip().str.capitalize()
    if ("annotation_notes" in frame.columns) :
        notes = frame["annotation_notes"].fillna("").astype(str).str.lower()
        frame["clipping_note"] = np.where(notes.str.contains("clipping") , "ada catatan clipping" , "tanpa catatan clipping")
    if ("segment_duration_s" in frame.columns) :
        rate = frame["ref_words"] / frame["segment_duration_s"].replace(0 , np.nan)
        frame["speaking_rate"] = pd.cut(rate , bins = [0 , 1.5 , 2.5 , 3.5 , np.inf] , right = False , labels = ["1. lambat (<1.5 kata/s)" , "2. sedang (1.5-2.5)" , "3. cepat (2.5-3.5)" , "4. sangat cepat (>=3.5)"]).astype(str)
    return frame

def breakdown_by_factor(frame : pd.DataFrame) -> pd.DataFrame :
    frame = frame.assign(total = "semua")
    tables = []
    for (column) in (["total"] + FACTORS) :
        if (column not in frame.columns) :
            continue
        grouped = frame.assign(value = frame[column].fillna("(kosong)").astype(str)).groupby("value" , sort = True)
        table = grouped[COUNT_KEYS].sum()
        table["n_utterances"] = grouped.size()
        table["n_speakers"] = grouped["speaker_id"].nunique()
        table["duration_s"] = grouped["segment_duration_s"].sum() if ("segment_duration_s" in frame.columns) else np.nan
        table["wer"] = [error_rate(errors , n) for (errors , n) in (zip(table["word_errors"] , table["ref_words"]))]
        table["cer"] = [error_rate(errors , n) for (errors , n) in (zip(table["char_errors"] , table["ref_chars"]))]
        tables.append(table.reset_index().assign(factor = column))
    columns = ["factor" , "value" , "n_utterances" , "n_speakers" , "duration_s" , "ref_words" , "word_sub" , "word_del" , "word_ins" , "wer" , "ref_chars" , "char_errors" , "cer"]
    return pd.concat(tables , ignore_index = True)[columns]

def mark_examples(frame : pd.DataFrame) -> pd.DataFrame :
    frame = frame.assign(example = "")
    for (_ , group) in (frame.groupby("speaker_id" , sort = True)) :
        ordered = group.sort_values(["wer" , "ref_words"] , ascending = [True , False] , kind = "stable")
        for (label , position) in (zip(["terbaik" , "median" , "terburuk"] , [0 , len(ordered) // 2 , len(ordered) - 1])) :
            frame.loc[ordered.index[position] , "example"] = label
    return frame
