"""Unit tests for the pure (non-network) helpers in the RAG demo.

These cover RRF fusion, the instruction helper, the metadata filter builders,
the empty-input rerank guard, and the evaluation metrics. None of them touch
Atlas, Voyage, or the LLM gateway, so they run without credentials.

Run:
    python -m unittest test_rag -v
"""
import os
import tempfile
import unittest
from unittest import mock

import config
import demo
import eval as evalmod
import ingest
import rag


def _doc(doc_id, title="t", text="x"):
    return {"id": doc_id, "title": title, "text": text}


class TestFuseRRF(unittest.TestCase):
    def test_dedup_and_order(self):
        # b appears high in both lists, so it should win after fusion.
        list_a = [_doc("a"), _doc("b"), _doc("c")]
        list_b = [_doc("b"), _doc("d")]
        fused = rag.fuse_rrf([list_a, list_b], k=60, limit=10)
        ids = [d["id"] for d in fused]
        self.assertEqual(ids[0], "b")
        self.assertEqual(set(ids), {"a", "b", "c", "d"})
        self.assertTrue(all("rrf_score" in d for d in fused))

    def test_scores_descending_and_limit(self):
        fused = rag.fuse_rrf([[_doc("a"), _doc("b"), _doc("c")]], limit=2)
        self.assertEqual(len(fused), 2)
        scores = [d["rrf_score"] for d in fused]
        self.assertEqual(scores, sorted(scores, reverse=True))

    def test_rrf_score_value(self):
        # Single list, single doc at rank 0 => 1 / (k + 1).
        fused = rag.fuse_rrf([[_doc("a")]], k=60)
        self.assertAlmostEqual(fused[0]["rrf_score"], 1.0 / 61)


class TestInstructionHelper(unittest.TestCase):
    def test_without_instruction(self):
        self.assertEqual(rag._query_with_instruction("q", None), "q")
        self.assertEqual(rag._query_with_instruction("q", ""), "q")

    def test_with_instruction(self):
        out = rag._query_with_instruction("q", "prefer charging docs")
        self.assertEqual(out, "q\n\nInstruction: prefer charging docs")


class TestVectorFilter(unittest.TestCase):
    def test_empty(self):
        self.assertIsNone(rag._vector_filter(None))
        self.assertIsNone(rag._vector_filter({}))

    def test_single_scalar(self):
        self.assertEqual(
            rag._vector_filter({"metadata.region": "US"}),
            {"metadata.region": {"$eq": "US"}},
        )

    def test_single_list_becomes_in(self):
        self.assertEqual(
            rag._vector_filter({"metadata.region": ["US", "EU"]}),
            {"metadata.region": {"$in": ["US", "EU"]}},
        )

    def test_multiple_wrapped_in_and(self):
        out = rag._vector_filter(
            {"metadata.region": "US", "metadata.doc_type": "policy"}
        )
        self.assertIn("$and", out)
        self.assertEqual(len(out["$and"]), 2)


class TestTextFilterClauses(unittest.TestCase):
    def test_empty(self):
        self.assertEqual(rag._text_filter_clauses(None), [])
        self.assertEqual(rag._text_filter_clauses({}), [])

    def test_scalar_uses_equals(self):
        self.assertEqual(
            rag._text_filter_clauses({"metadata.region": "US"}),
            [{"equals": {"path": "metadata.region", "value": "US"}}],
        )

    def test_list_uses_in(self):
        self.assertEqual(
            rag._text_filter_clauses({"metadata.region": ["US", "EU"]}),
            [{"in": {"path": "metadata.region", "value": ["US", "EU"]}}],
        )


class TestRerankGuard(unittest.TestCase):
    def test_empty_docs_short_circuits(self):
        # Must return [] without constructing a Voyage client (no network).
        self.assertEqual(rag.rerank_documents("q", []), [])


class TestChunking(unittest.TestCase):
    def test_short_text_single_chunk(self):
        self.assertEqual(ingest.chunk_text("a b c", size=10), ["a b c"])

    def test_empty_text(self):
        self.assertEqual(ingest.chunk_text("", size=10), [])
        self.assertEqual(ingest.chunk_text("   ", size=10), [])

    def test_disabled_when_size_zero(self):
        text = "one two three four five"
        self.assertEqual(ingest.chunk_text(text, size=0), [text])

    def test_long_text_splits_with_overlap(self):
        words = [f"w{i}" for i in range(10)]
        chunks = ingest.chunk_text(" ".join(words), size=4, overlap=1)
        # step = size - overlap = 3 => starts at 0, 3, 6, 9.
        self.assertEqual(chunks[0], "w0 w1 w2 w3")
        self.assertEqual(chunks[1], "w3 w4 w5 w6")
        self.assertTrue(chunks[-1].endswith("w9"))

    def test_chunk_documents_single_keeps_id(self):
        docs = [{"id": "d1", "title": "T", "text": "a b c", "metadata": {"region": "US"}}]
        out = ingest.chunk_documents(docs, size=10, overlap=2)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0]["id"], "d1")
        self.assertEqual(out[0]["doc_id"], "d1")
        self.assertEqual(out[0]["chunk_index"], 0)
        self.assertEqual(out[0]["metadata"], {"region": "US"})

    def test_chunk_documents_multi_suffixes_id(self):
        text = " ".join(f"w{i}" for i in range(10))
        docs = [{"id": "d1", "title": "T", "text": text, "metadata": {}}]
        out = ingest.chunk_documents(docs, size=4, overlap=1)
        self.assertGreater(len(out), 1)
        self.assertEqual(out[0]["id"], "d1#0")
        self.assertEqual(out[1]["id"], "d1#1")
        self.assertTrue(all(c["doc_id"] == "d1" for c in out))


class TestSourceLoaderHelpers(unittest.TestCase):
    def test_doc_id_from_path(self):
        self.assertEqual(ingest._doc_id_from_path("policy/Payment Terms.md"),
                         "policy/payment_terms")
        self.assertEqual(ingest._doc_id_from_path("Receiving.txt"), "receiving")

    def test_extract_title_uses_h1(self):
        self.assertEqual(ingest._extract_title("\n# Real Title\nbody", "fb"),
                         "Real Title")

    def test_extract_title_falls_back(self):
        self.assertEqual(ingest._extract_title("no heading here", "Fallback"),
                         "Fallback")


class TestLoadSourceDir(unittest.TestCase):
    def test_loads_md_txt_with_metadata_and_doc_type(self):
        with tempfile.TemporaryDirectory() as root:
            os.makedirs(os.path.join(root, "policy"))
            with open(os.path.join(root, "readme.txt"), "w", encoding="utf-8") as fh:
                fh.write("top level note")
            with open(os.path.join(root, "policy", "terms.md"), "w", encoding="utf-8") as fh:
                fh.write("# Payment Terms\nNet 30 from ship date.")
            with open(os.path.join(root, "empty.md"), "w", encoding="utf-8") as fh:
                fh.write("   ")
            docs = ingest.load_source_dir(root, supplier="ACME", region="US",
                                          version="v1")
        by_id = {d["id"]: d for d in docs}
        # Empty file skipped; both non-empty files loaded.
        self.assertEqual(set(by_id), {"readme", "policy/terms"})
        self.assertEqual(by_id["readme"]["metadata"]["doc_type"], "document")
        self.assertEqual(by_id["policy/terms"]["metadata"]["doc_type"], "policy")
        self.assertEqual(by_id["policy/terms"]["title"], "Payment Terms")
        self.assertEqual(by_id["readme"]["metadata"],
                         {"supplier": "ACME", "region": "US", "version": "v1",
                          "doc_type": "document"})

    def test_pdf_round_trip(self):
        try:
            from pypdf import PdfWriter
        except ImportError:
            self.skipTest("pypdf not installed")
        with tempfile.TemporaryDirectory() as root:
            writer = PdfWriter()
            writer.add_blank_page(width=72, height=72)
            path = os.path.join(root, "spec.pdf")
            with open(path, "wb") as fh:
                writer.write(fh)
            # Blank page extracts to empty text, so the file is skipped.
            self.assertEqual(ingest.load_source_dir(root), [])


class TestDemoFilterParser(unittest.TestCase):
    def test_none_when_empty(self):
        self.assertIsNone(demo.parse_filters(None))
        self.assertIsNone(demo.parse_filters([]))

    def test_single_pair(self):
        self.assertEqual(demo.parse_filters(["region=US"]),
                         {"metadata.region": "US"})

    def test_multiple_fields(self):
        self.assertEqual(
            demo.parse_filters(["region=US", "doc_type=policy"]),
            {"metadata.region": "US", "metadata.doc_type": "policy"},
        )

    def test_repeated_field_becomes_list(self):
        self.assertEqual(demo.parse_filters(["region=US", "region=EU"]),
                         {"metadata.region": ["US", "EU"]})

    def test_bad_format_raises(self):
        with self.assertRaises(SystemExit):
            demo.parse_filters(["regionUS"])

    def test_unknown_field_raises(self):
        with self.assertRaises(SystemExit):
            demo.parse_filters(["color=blue"])


class _StubResult:
    def __init__(self, embeddings):
        self.embeddings = embeddings


class _StubContextualResponse:
    def __init__(self, results):
        self.results = results


class _StubVoyage:
    """Records calls and returns one [len(text)] vector per chunk."""

    def __init__(self):
        self.calls = []

    def contextualized_embed(self, inputs, model, input_type, output_dimension=None):
        self.calls.append((inputs, model, input_type, output_dimension))
        results = [_StubResult([[float(len(t))] for t in doc]) for doc in inputs]
        return _StubContextualResponse(results)


class TestGroupByDoc(unittest.TestCase):
    def test_groups_preserve_order(self):
        chunks = [
            {"id": "a#0", "doc_id": "a", "text": "a0"},
            {"id": "a#1", "doc_id": "a", "text": "a1"},
            {"id": "b", "doc_id": "b", "text": "b0"},
        ]
        groups = ingest._group_by_doc(chunks)
        self.assertEqual([[c["text"] for c in g] for g in groups],
                         [["a0", "a1"], ["b0"]])

    def test_falls_back_to_id_without_doc_id(self):
        groups = ingest._group_by_doc([{"id": "z", "text": "t"}])
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0][0]["id"], "z")


class TestContextualScatter(unittest.TestCase):
    def test_scatters_vectors_in_chunk_order(self):
        chunks = [
            {"id": "a#0", "doc_id": "a", "text": "aa"},
            {"id": "a#1", "doc_id": "a", "text": "bbb"},
            {"id": "c", "doc_id": "c", "text": "d"},
        ]
        vo = _StubVoyage()
        ingest._embed_contextual(vo, chunks)
        self.assertEqual(chunks[0]["embedding"], [2.0])
        self.assertEqual(chunks[1]["embedding"], [3.0])
        self.assertEqual(chunks[2]["embedding"], [1.0])
        # Grouped per document, tagged as document input, with configured dims.
        self.assertEqual(vo.calls[0][1], config.VOYAGE_EMBED_MODEL)
        self.assertEqual(vo.calls[0][2], "document")
        self.assertEqual(vo.calls[0][3], config.EMBED_DIMENSIONS)

    def test_includes_title_in_input(self):
        # Title must be prepended (same input as the standard path), not dropped.
        chunks = [{"id": "a", "doc_id": "a", "title": "T", "text": "body"}]
        vo = _StubVoyage()
        ingest._embed_contextual(vo, chunks)
        self.assertEqual(vo.calls[0][0], [["T\nbody"]])


class TestRankFusionPipeline(unittest.TestCase):
    def test_structure_and_overfetch(self):
        pipe = rag._rank_fusion_pipeline("payment terms", [0.1, 0.2], limit=10,
                                         overfetch=3)
        fusion = pipe[0]["$rankFusion"]
        arms = fusion["input"]["pipelines"]
        self.assertEqual(set(arms), {"vector", "text"})
        # Each arm overfetches limit * overfetch before fusion.
        self.assertEqual(arms["vector"][0]["$vectorSearch"]["limit"], 30)
        self.assertEqual(arms["text"][-1]["$limit"], 30)
        # Final limit and fused score projection.
        self.assertEqual(pipe[1], {"$limit": 10})
        self.assertEqual(pipe[2]["$project"]["rrf_score"], {"$meta": "score"})

    def test_filters_pushed_into_both_arms(self):
        pipe = rag._rank_fusion_pipeline(
            "q", [0.0], limit=5, filters={"metadata.region": "US"})
        arms = pipe[0]["$rankFusion"]["input"]["pipelines"]
        self.assertEqual(arms["vector"][0]["$vectorSearch"]["filter"],
                         {"metadata.region": {"$eq": "US"}})
        self.assertIn("compound", arms["text"][0]["$search"])
        self.assertEqual(
            arms["text"][0]["$search"]["compound"]["filter"],
            [{"equals": {"path": "metadata.region", "value": "US"}}],
        )

    def test_no_filter_omits_filter_keys(self):
        pipe = rag._rank_fusion_pipeline("q", [0.0], limit=5)
        arms = pipe[0]["$rankFusion"]["input"]["pipelines"]
        self.assertNotIn("filter", arms["vector"][0]["$vectorSearch"])
        self.assertNotIn("compound", arms["text"][0]["$search"])


class TestVectorIndexDefinition(unittest.TestCase):
    def test_dimensions_follow_config(self):
        with mock.patch.object(config, "EMBED_DIMENSIONS", 512), \
                mock.patch.object(config, "VECTOR_QUANTIZATION", "none"):
            field = ingest.vector_index_definition()["fields"][0]
        self.assertEqual(field["numDimensions"], 512)
        self.assertNotIn("quantization", field)

    def test_quantization_opt_in(self):
        with mock.patch.object(config, "VECTOR_QUANTIZATION", "binary"):
            field = ingest.vector_index_definition()["fields"][0]
        self.assertEqual(field["quantization"], "binary")

    def test_keeps_metadata_filter_fields(self):
        paths = {f.get("path") for f in ingest.vector_index_definition()["fields"]}
        self.assertTrue({"metadata.region", "metadata.doc_type"} <= paths)


class TestBatchByBudget(unittest.TestCase):
    def test_splits_on_count(self):
        items = list(range(5))
        batches = list(ingest._batch_by_budget(items, lambda x: 1, max_count=2,
                                               max_tokens=1000))
        self.assertEqual(batches, [[0, 1], [2, 3], [4]])

    def test_splits_on_token_budget(self):
        items = ["aa", "bb", "cc"]  # each ~ sizer 10
        batches = list(ingest._batch_by_budget(items, lambda x: 10, max_count=100,
                                               max_tokens=15))
        self.assertEqual(batches, [["aa"], ["bb"], ["cc"]])

    def test_oversized_item_emitted_alone(self):
        batches = list(ingest._batch_by_budget([5, 100, 5], lambda x: x,
                                               max_count=10, max_tokens=20))
        self.assertEqual(batches, [[5], [100], [5]])


class TestWithRetries(unittest.TestCase):
    def test_succeeds_after_transient_failures(self):
        calls = {"n": 0}

        def flaky():
            calls["n"] += 1
            if calls["n"] < 3:
                raise RuntimeError("transient")
            return "ok"

        with mock.patch.object(ingest.time, "sleep") as sleep:
            self.assertEqual(ingest._with_retries("embed", flaky), "ok")
        self.assertEqual(calls["n"], 3)
        self.assertEqual(sleep.call_count, 2)

    def test_reraises_after_max_retries(self):
        def always_fails():
            raise RuntimeError("down")

        with mock.patch.object(ingest.time, "sleep"):
            with self.assertRaises(RuntimeError):
                ingest._with_retries("embed", always_fails)


class TestEvalDocIds(unittest.TestCase):
    def test_collapses_chunks_to_doc_id(self):
        ranked = [
            {"id": "d1#0", "doc_id": "d1"},
            {"id": "d1#1", "doc_id": "d1"},
            {"id": "d2#0", "doc_id": "d2"},
        ]
        self.assertEqual(evalmod._ids(ranked), ["d1", "d2"])

    def test_fallback_to_id_when_no_doc_id(self):
        self.assertEqual(evalmod._ids([{"id": "a"}, {"id": "b"}]), ["a", "b"])


class TestEvalMetrics(unittest.TestCase):
    def test_recall_at_k(self):
        ranked = ["a", "b", "c", "d", "e"]
        self.assertEqual(evalmod.recall_at_k(ranked, ["a", "z"], k=5), 0.5)
        self.assertEqual(evalmod.recall_at_k(ranked, [], k=5), 0.0)

    def test_mrr(self):
        self.assertEqual(evalmod.mrr(["x", "a", "b"], ["a"]), 0.5)
        self.assertEqual(evalmod.mrr(["x", "y"], ["a"]), 0.0)

    def test_ndcg_perfect_is_one(self):
        ranked = ["a", "b"]
        self.assertAlmostEqual(evalmod.ndcg_at_k(ranked, ["a", "b"], k=10), 1.0)

    def test_ndcg_zero_when_no_hits(self):
        self.assertEqual(evalmod.ndcg_at_k(["x", "y"], ["a"], k=10), 0.0)


class TestEmbedQueryModel(unittest.TestCase):
    """embed_query uses the (possibly asymmetric) query model, not the doc model."""

    def test_defaults_query_model_to_embed_model(self):
        # Unset VOYAGE_QUERY_MODEL mirrors the document embed model (symmetric).
        self.assertEqual(config.VOYAGE_QUERY_MODEL, config.VOYAGE_EMBED_MODEL)

    def test_embed_query_uses_query_model_and_dims(self):
        calls = {}

        class _Result:
            embeddings = [[0.1, 0.2]]

        class _VO:
            def embed(self, texts, model, input_type, output_dimension=None):
                calls["args"] = (texts, model, input_type, output_dimension)
                return _Result()

        with mock.patch.object(config, "get_voyage_client", return_value=_VO()), \
                mock.patch.object(config, "VOYAGE_QUERY_MODEL", "voyage-4-lite"), \
                mock.patch.object(config, "VOYAGE_QUERY_CONTEXTUAL", False), \
                mock.patch.object(config, "EMBED_DIMENSIONS", 512):
            vec = rag.embed_query("hello")

        self.assertEqual(vec, [0.1, 0.2])
        self.assertEqual(calls["args"], (["hello"], "voyage-4-lite", "query", 512))


if __name__ == "__main__":
    unittest.main()
