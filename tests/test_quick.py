"""Smoke tests for the high-level API and CLI."""

import numpy as np
import pandas as pd
import pytest

import tmap
from tmap.cli import main
from tmap.layout import OGDF_AVAILABLE


@pytest.mark.skipif(not OGDF_AVAILABLE, reason="requires OGDF")
def test_smiles_alignment_and_cli(tmp_path):
    pytest.importorskip("rdkit")
    df = pd.DataFrame({"s": ["CC", "bad", "CCO", "CO"], "score": [2, 5, 7, 8]}, index=[4, 5, 6, 7])
    model, viz = tmap.from_smiles(df, smiles="s", properties=["mw"])
    assert len(model.embedding_) == 3
    np.testing.assert_array_equal(viz._columns["score"].values, [2, 7, 8])
    assert len(viz._columns["mw"].values) == 3
    csv, out = tmp_path / "input.csv", tmp_path / "map.html"
    df.to_csv(csv, index=False)
    main(["build", str(csv), "--smiles", "s", "--color", "MW,LogP", "-o", str(out)])
    assert "LogP" in out.read_text()


@pytest.mark.skipif(not OGDF_AVAILABLE, reason="requires OGDF")
def test_embeddings(tmp_path):
    path = tmp_path / "vectors.npy"
    np.save(path, np.eye(4))
    model, viz = tmap.from_embeddings(path, metadata={"group": ["z", "a", "z", "a"]})
    assert len(model.tree_.edges) == 3
    assert "group" in viz.to_html()


@pytest.mark.skipif(not OGDF_AVAILABLE, reason="requires OGDF")
def test_mixed_structures(tmp_path):
    bio = pytest.importorskip("Bio.PDB")
    path = tmp_path / "a.pdb"
    path.write_text(
        "ATOM      1  CA  ALA A   1       1.000   2.000   3.000  1.00 80.00           C\n"
        "HETATM    2  C1  LIG A   2       1.000   2.000   3.000  1.00 30.00           C\nEND\n"
    )
    writer = bio.MMCIFIO()
    writer.set_structure(bio.PDBParser(QUIET=True).get_structure("b", path))
    writer.save(str(tmp_path / "b.mmcif"))
    _, seqs, props = tmap.read_structure_dir(tmp_path)
    assert seqs == ["A", "A"]
    assert props["has_ligand"].all()
    assert props["chains"].tolist() == ["A", "A"]
    np.testing.assert_array_equal(props["mean_bfactor"], [80, 80])
    out = tmp_path / "map.html"
    assert tmap.from_structures(tmp_path, embeddings=np.eye(2), output=out) == out
    hits = tmp_path / "hits.m8"
    hits.write_text("b\ta\t90\t1\t0\t0\t1\t1\t1\t1\t1e-5\t20\n")
    _, viz = tmap.from_structures(tmp_path, alignment=hits)
    assert viz._columns["ID"].values == ["b", "a"]


def test_repeated_smiles_keep_mask_and_order():
    pytest.importorskip("rdkit")
    data = ["CC", "", "CO", "CC"]
    fps, valid = tmap.fingerprints_from_smiles(data * 250, return_valid=True)
    np.testing.assert_array_equal(valid, np.tile([True, False, True, True], 250))
    np.testing.assert_array_equal(fps, np.tile(tmap.fingerprints_from_smiles(data), (250, 1)))


@pytest.mark.skipif(not OGDF_AVAILABLE, reason="requires OGDF")
def test_scalar_parquet_column_is_a_one_feature_matrix(tmp_path):
    pytest.importorskip("pyarrow")
    path = tmp_path / "values.parquet"
    pd.DataFrame({"x": [1.0, 2.0, 3.0]}).to_parquet(path)
    model, _ = tmap.from_embeddings(path, metric="euclidean")
    assert model.embedding_.shape == (3, 2)
