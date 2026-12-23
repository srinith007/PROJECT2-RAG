import unittest
import tempfile
from pathlib import Path
from io import BytesIO
from unittest.mock import patch

from docx import Document
from streamlit.testing.v1 import AppTest
import rag


class AssistantTests(unittest.TestCase):
    def setUp(self):
        # Keep UI tests independent of the number of bundled demo files.
        temp = self.enterContext(tempfile.TemporaryDirectory())
        self.enterContext(patch.object(rag, "SAMPLES", Path(temp) / "documents"))
        self.enterContext(patch.object(rag, "DOCUMENTS", Path(temp) / "private" / "documents"))

    def test_sample_and_private_upload_are_separate(self):
        rag.SAMPLES.mkdir()
        sample = rag.SAMPLES / "note.txt"
        sample.write_bytes(b"public")
        self.assertEqual(rag.save_document(sample.name, b"public"), sample)
        saved = rag.save_document(sample.name, b"personal")
        self.assertEqual(saved, rag.DOCUMENTS / sample.name)
        self.assertEqual(sample.read_bytes(), b"public")
        self.assertEqual(rag.library()["note.txt (local)"], saved)
        self.assertEqual(rag.library()["note.txt"], sample)

    def test_long_document_picker(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(rag, "DOCUMENTS", Path(tmp)):
            for i in range(98):
                (Path(tmp) / f"note-{i}.txt").write_text(f"Note {i}")
            app = AppTest.from_file(str(rag.ROOT / "app.py"), default_timeout=30).run()
            self.assertEqual(len(app.pills[0].options), 100)
            next(b for b in app.button if b.label == "Select all").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(len(app.pills[0].value), 100)
            self.assertLess(len(app.text), 10)
            app.pills[0].set_value(["note-97.txt"]).run()
            self.assertEqual(list(app.session_state["documents"]), ["note-97.txt"])

    @patch.dict("os.environ", PINECONE_API_KEY="", OPENROUTER_API_KEY="test")
    @patch("rag.Pinecone")
    @patch("rag.httpx.post")
    def test_sparse_chat(self, post, pinecone):
        post.return_value.json.return_value = {"choices": [{"message": {"content": "Rice [Page 2]"}}]}
        app = AppTest.from_file(str(rag.ROOT / "app.py"), default_timeout=30).run()
        app.radio[0].set_value("Sparse (BM25 Plus)").run()
        app.chat_input[0].set_value("Basmati").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["history"][-1]["answer"], "Rice [Page 2]")
        self.assertTrue(all("Basmati" in c["text"] for c in app.session_state["history"][-1]["chunks"]))
        app.chat_input[0].set_value("xyzunknown123").run()
        self.assertEqual(app.session_state["history"][-1]["answer"], rag.UNKNOWN)
        pinecone.assert_not_called()
        post.assert_called_once()

    @patch.dict("os.environ", PINECONE_API_KEY="test")
    @patch("rag.Pinecone")
    @patch("rag.prepare")
    @patch("rag.stored_counts")
    def test_embed_selected(self, counts, prepare, client):
        with tempfile.TemporaryDirectory() as tmp, patch.object(rag, "DOCUMENTS", Path(tmp)):
            pdf, note = [rag.extract(p.name, p.read_bytes()) for p in rag.library().values()]
            before = {rag.namespace_for(pdf): len(pdf)}
            counts.side_effect = [before, {**before, rag.namespace_for(note): len(note)}, OSError()]
            app = AppTest.from_file(str(rag.ROOT / "app.py"), default_timeout=30).run()
            def click(label):
                next(b for b in app.button if b.label == label).click().run()
                self.assertFalse(app.exception)
            click("Upload")
            self.assertTrue(app.checkbox[0].disabled)
            self.assertIn("Yet to embed", app.checkbox[1].label)
            click("Select pending")
            prepare.assert_not_called()
            click("Embed selected (1)")
            prepare.assert_called_once_with(client.return_value.__enter__.return_value, note)
            self.assertIn("Embedded", app.checkbox[1].label)
            click("Refresh status")
            self.assertIn("Status unavailable", app.checkbox[0].label)

    def test_pdf(self):
        pdf = rag.ROOT / "examples" / "grocery-list.pdf"
        records = rag.extract(pdf.name, pdf.read_bytes())
        self.assertEqual({r["source"] for r in records}, {"Page 1", "Page 2"})

    def test_word_table(self):
        doc = Document()
        doc.add_paragraph("Workshop")
        doc.add_table(rows=1, cols=1).cell(0, 0).text = "Room 318"
        buf = BytesIO()
        doc.save(buf)
        self.assertIn("Room 318", rag.extract("notes.docx", buf.getvalue())[0]["text"])

    def test_text(self):
        for ext in ("txt", "md", "csv"):
            self.assertEqual(rag.extract("notes." + ext, b"first,second")[0]["source"], "Passage 1")
        with self.assertRaises(ValueError):
            rag.extract("empty.txt", b" ")

    def test_keyword_beyond_dense(self):
        records = rag.extract("notes.md", ("Morning meeting\n" * 200 + "Zephyr").encode())
        self.assertTrue(any("Zephyr" in row["text"] for row in rag.hybrid(records[:1], records, "Zephyr")))

    @patch.dict("os.environ", OPENROUTER_API_KEY="test")
    @patch("rag.httpx.post")
    def test_citations(self, post):
        for value in ("Friday [Page 32]", "Thursday [Page 2]", "Monday [Passage 32]"):
            post.return_value.json.return_value = {"choices": [{"message": {"content": value}}]}
            result = rag.answer("When?", [{"text": "Friday", "source": "Page 32"}])
            self.assertEqual(result, value if "Page 32" in value else rag.UNKNOWN)

    @patch.dict("os.environ", PINECONE_API_KEY="test", OPENROUTER_API_KEY="test")
    @patch("rag.Pinecone")
    @patch("rag.prepare", return_value=(None, "test"))
    @patch("rag.retrieve", return_value=[{"text": "Meet Friday", "source": "Passage 1"}])
    @patch("rag.answer", return_value="Friday [Passage 1]")
    def test_chat(self, answer, retrieve, prepare, client):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.enterContext(patch.object(rag, "DOCUMENTS", Path(directory.name)))
        app = AppTest.from_file(str(rag.ROOT / "app.py"), default_timeout=20).run()
        self.assertFalse(app.exception)
        self.assertTrue(app.chat_input)
        next(b for b in app.button if b.label == "Select all").click().run()
        self.assertEqual(len(app.session_state["documents"]), 2)
        app.pills[0].set_value(["workshop.md"]).run()
        self.assertEqual(list(app.session_state["documents"]), ["workshop.md"])
        next(b for b in app.button if b.label == "Upload").click().run()
        app.file_uploader[0].set_value(("notes.txt", b"Meet Friday", "text/plain")).run()
        prepare.assert_not_called()
        app.chat_input[0].set_value("When?").run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.chat_message), 2)
        self.assertIn("Friday", app.chat_message[1].text[0].value)
        def switch(label):
            next(button for button in app.button if button.label == label).click().run()
            self.assertFalse(app.exception)
        switch("Upload")
        self.assertFalse(app.chat_message)
        switch("Chat")
        self.assertEqual(len(app.chat_message), 2)
        switch("Upload")
        app.file_uploader[0].set_value(("notes.txt", b"Meet Monday", "text/plain")).run()
        self.assertFalse(app.chat_message)
        self.assertEqual(app.session_state["documents"]["notes (2).txt"][0]["text"], "Meet Monday")
        answer.assert_called_once()
        reopened = AppTest.from_file(str(rag.ROOT / "app.py"), default_timeout=20).run()
        self.assertIn("notes.txt", reopened.pills[0].options)
        next(b for b in reopened.button if b.label == "Clear selection").click().run()
        self.assertFalse(reopened.chat_input)
        reopened.pills[0].set_value(["workshop.md", "notes.txt"]).run()
        self.assertEqual(set(reopened.session_state["documents"]), {"workshop.md", "notes.txt"})
        next(b for b in reopened.button if b.label == "Select all").click().run()
        reopened.chat_input[0].set_value("When?").run()
        self.assertFalse(reopened.exception)
        self.assertEqual(len(answer.call_args.args[1]), 4)
        self.assertEqual(answer.call_args.args[1][-1]["source"], "Doc 4 · Passage 1")


if __name__ == "__main__":
    unittest.main()
