"""End-to-end protein map entry points, without external tools or downloads."""

import numpy as np
import pytest

import tmap
from tmap.layout import OGDF_AVAILABLE
from tmap.visualization import TmapViz
from tmap.visualization import protein_maps as maps


def test_foldseek_normalizes_before_ranking(tmp_path):
    hits = tmp_path / "scores.tsv"
    hits.write_text("p2 p2 25\np2 p0 35\np0 p1 60\np0 p2 35\np0 p0 100\np1 p1 100\np1 p0 60\n")
    graph = maps._foldseek_hits(hits, 3, 1)
    np.testing.assert_array_equal(graph.indices[:, 0], [2, 0, 0])
    np.testing.assert_allclose(graph.distances[:, 0], [0.3, 0.4, 0.3])


@pytest.mark.skipif(not OGDF_AVAILABLE, reason="requires OGDF")
def test_proteins_directory_and_ordered_inputs(tmp_path, monkeypatch):
    a, b = tmp_path / "a.pdb.gz", tmp_path / "b.cif"
    a.touch()
    b.touch()

    def foldseek(paths, k, threads):
        assert paths == [a, b] and k == 1
        return maps.KNNGraph.from_arrays([[1], [0]], [[0.25], [0.25]])

    monkeypatch.setattr(maps, "_foldseek", foldseek)
    viz = tmap.proteins(tmp_path)
    assert isinstance(viz, TmapViz)
    assert viz.labels[0].values == ["a", "b"]
    output = viz.write_static(tmp_path / "output")
    assert (output / "structures" / "a.pdb.gz").is_file()
    viz = tmap.proteins([b, a], distances=[[0, 2], [2, 0]])
    assert viz.labels[0].values == ["b", "a"]
    assert tmap.proteins(a).n_points == 1
    with pytest.raises(ValueError, match="embedding"):
        tmap.proteins([a, b], embeddings=[[1]])


@pytest.mark.skipif(not OGDF_AVAILABLE, reason="requires OGDF")
def test_fasta_auto_and_precomputed(tmp_path, monkeypatch):
    fasta = tmp_path / "domains.fa"
    fasta.write_text(">z note\nMGVV\n>a\nMYQ\n")

    def embed(sequences, model, device):
        assert sequences == ["MGVV", "MYQ"]
        return np.eye(2)

    monkeypatch.setattr(maps, "_esm2", embed)
    viz = tmap.proteins(fasta)
    assert viz.labels[0].values == ["z", "a"]
    assert viz.layouts[0].values == [4, 3]
    assert tmap.proteins(fasta, embeddings=np.eye(2)).n_points == 2


def test_boltz_pose_distances_remove_rigid_motion(tmp_path):
    pytest.importorskip("Bio.PDB")
    files = []
    for i, (offset, shift) in enumerate([(0, 0), (7, 0), (1, 3)]):
        path = tmp_path / f"sample_model_{i}.pdb"
        lines = []
        for j, (x, y, chain) in enumerate(
            [(0, 0, "A"), (2, 0, "A"), (0, 2, "A"), (3 + shift, 1, "B")], 1
        ):
            lines.append(
                f"ATOM  {j:5}  CA  ALA {chain}{j:4}    "
                f"{x + offset:8.3f}{y:8.3f}{0:8.3f}  1.00 20.00           C\n"
            )
        path.write_text("".join(lines))
        files.append(path)
    np.testing.assert_allclose(maps._pose_distances(files, "A")[0], [0, 0, 3], atol=1e-6)
    if OGDF_AVAILABLE:
        assert tmap.boltz(tmp_path).n_points == 3
