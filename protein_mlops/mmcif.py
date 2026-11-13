"""Read a protein structure from an mmCIF file: sequence and C-alpha coordinates per chain."""
import warnings
from pathlib import Path

import numpy as np
from Bio.Data.PDBData import protein_letters_3to1
from Bio.PDB.MMCIFParser import MMCIFParser


def parse_structure(path):
    """Return [{"entry", "chain", "seq", "ca"}] for the first model.

    Only standard amino acids with a C-alpha atom are kept. Waters, ligands and
    unknown residues are skipped, so len(seq) always equals len(ca).
    """
    path = Path(path)
    entry = path.stem.upper()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        structure = MMCIFParser(QUIET=True).get_structure(entry, str(path))
    model = next(iter(structure))
    chains = []
    for chain in model:
        seq, ca = [], []
        for res in chain:
            if res.id[0] != " " or "CA" not in res:
                continue
            letter = protein_letters_3to1.get(res.get_resname().upper())
            if letter is None:
                continue
            seq.append(letter)
            ca.append(res["CA"].coord)
        if seq:
            chains.append(
                {"entry": entry, "chain": chain.id, "seq": "".join(seq),
                 "ca": np.asarray(ca, dtype=np.float32)}
            )
    return chains
