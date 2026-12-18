"""
Unit tests for CLI interface
"""

import os
import sys
import tempfile
import unittest
from unittest.mock import patch, MagicMock, mock_open
import argparse

from langvio.cli import main, list_available_models


class TestCLI(unittest.TestCase):
    """Test cases for CLI interface"""

    def setUp(self):
        """Set up test fixtures"""
        self.test_image = None
        self.test_video = None
        
    def tearDown(self):
        """Clean up test fixtures"""
        if self.test_image and os.path.exists(self.test_image):
            os.unlink(self.test_image)
        if self.test_video and os.path.exists(self.test_video):
            os.unlink(self.test_video)

    @patch.dict(os.environ, {"OPENROUTER_API_KEY": "from-dotenv"})
    @patch('langvio.cli.list_available_models')
    @patch('langvio.cli.setup_logging')
    def test_api_flags_override_environment(self, mock_logging, mock_list):
        """--api-key / --api-model / --backend override .env values"""
        argv = [
            'langvio', '-q', 'x', '-m', 'x.jpg', '--list-models', '--api-key', 'from-cli',
            '--api-model', 'qwen/qwen3-vl-8b-instruct', '--backend', 'api',
        ]
        with patch('langvio.cli.sys.argv', argv):
            self.assertEqual(main(), 0)

        from langvio.llm.qwen_api import api_settings, resolve_backend

        settings = api_settings({})
        self.assertEqual(settings["api_key"], "from-cli")
        self.assertEqual(settings["model"], "qwen/qwen3-vl-8b-instruct")
        self.assertEqual(resolve_backend({}), "api")
        for var in ("QWEN_API_KEY", "QWEN_API_MODEL", "LANGVIO_BACKEND"):
            os.environ.pop(var, None)

    @patch('langvio.cli.sys.argv', ['langvio', '--list-models'])
    @patch('langvio.cli.list_available_models')
    @patch('langvio.cli.setup_logging')
    def test_list_models_flag(self, mock_logging, mock_list):
        """Test --list-models flag"""
        try:
            result = main()
            mock_list.assert_called_once()
            self.assertEqual(result, 0)
        except SystemExit:
            # argparse may call sys.exit, which is fine
            pass

    @patch('langvio.cli.sys.argv', ['langvio', '--list-models'])
    @patch('langvio.registry')
    def test_list_available_models(self, mock_registry):
        """Test list_available_models function"""
        mock_registry.list_llm_processors.return_value = {"qwen": MagicMock(), "qwen-7b": MagicMock()}
        mock_registry.list_vision_processors.return_value = {"qwen_vlm_3b": MagicMock()}
        
        # Capture stdout
        import io
        from contextlib import redirect_stdout
        f = io.StringIO()
        with redirect_stdout(f):
            list_available_models()
        output = f.getvalue()
        
        self.assertIn("Available LLM Processors", output)
        self.assertIn("Available Vision Processors", output)
        self.assertIn("qwen", output)
        self.assertIn("qwen_vlm_3b", output)

    @patch('langvio.cli.sys.argv', ['langvio', '--query', 'test', '--media', 'nonexistent.jpg'])
    @patch('langvio.cli.setup_logging')
    def test_media_file_not_found(self, mock_logging):
        """Test error when media file doesn't exist"""
        with patch('langvio.cli.os.path.exists', return_value=False):
            result = main()
            self.assertEqual(result, 1)

    @patch('langvio.cli.sys.argv', ['langvio', '--query', 'test', '--media', 'test.txt'])
    @patch('langvio.cli.setup_logging')
    def test_unsupported_media_format(self, mock_logging):
        """Test error for unsupported media format"""
        with patch('langvio.cli.os.path.exists', return_value=True):
            with patch('langvio.cli.is_image_file', return_value=False):
                with patch('langvio.cli.is_video_file', return_value=False):
                    result = main()
                    self.assertEqual(result, 1)

    @patch('langvio.cli.sys.argv', ['langvio', '--query', 'Count people', '--media', 'test.jpg'])
    @patch('langvio.cli.setup_logging')
    @patch('langvio.cli.create_pipeline')
    @patch('langvio.cli.is_image_file', return_value=True)
    @patch('langvio.cli.os.path.exists', return_value=True)
    def test_successful_processing(self, mock_exists, mock_is_image, mock_create_pipeline, mock_logging):
        """Test successful processing"""
        # Create a temporary image file
        with tempfile.NamedTemporaryFile(mode='w', suffix='.jpg', delete=False) as f:
            self.test_image = f.name
        
        mock_pipeline = MagicMock()
        mock_pipeline.process.return_value = {
            "query": "Count people",
            "media_path": self.test_image,
            "media_type": "image",
            "output_path": "output.jpg",
            "explanation": "Found 3 people",
            "detections": {
                "frame_0": [
                    {"label": "person", "confidence": 0.9},
                    {"label": "person", "confidence": 0.8},
                ]
            }
        }
        mock_pipeline.config.config = {"media": {"output_dir": "./output"}}
        mock_create_pipeline.return_value = mock_pipeline
        
        with patch('langvio.cli.sys.argv', ['langvio', '--query', 'Count people', '--media', self.test_image]):
            with patch('langvio.cli.print') as mock_print:
                result = main()
                self.assertEqual(result, 0)
                mock_print.assert_called()

    @patch('langvio.cli.sys.argv', ['langvio', '--query', 'test', '--media', 'test.jpg', '--output', '/custom/output'])
    @patch('langvio.cli.setup_logging')
    @patch('langvio.cli.create_pipeline')
    @patch('langvio.cli.is_image_file', return_value=True)
    @patch('langvio.cli.os.path.exists', return_value=True)
    @patch('langvio.cli.os.makedirs')
    def test_custom_output_directory(self, mock_makedirs, mock_exists, mock_is_image, mock_create_pipeline, mock_logging):
        """Test custom output directory"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.jpg', delete=False) as f:
            self.test_image = f.name
        
        mock_pipeline = MagicMock()
        mock_pipeline.process.return_value = {
            "query": "test",
            "media_path": self.test_image,
            "media_type": "image",
            "output_path": "output.jpg",
            "explanation": "Test",
            "detections": {}
        }
        mock_pipeline.config.config = {"media": {"output_dir": "./output"}}
        mock_create_pipeline.return_value = mock_pipeline
        
        with patch('langvio.cli.sys.argv', ['langvio', '--query', 'test', '--media', self.test_image, '--output', '/custom/output']):
            result = main()
            mock_makedirs.assert_called_once_with('/custom/output', exist_ok=True)
            self.assertEqual(mock_pipeline.config.config["media"]["output_dir"], '/custom/output')

    @patch('langvio.cli.sys.argv', ['langvio', '--query', 'test', '--media', 'test.jpg'])
    @patch('langvio.cli.setup_logging')
    @patch('langvio.cli.create_pipeline')
    @patch('langvio.cli.is_image_file', return_value=True)
    @patch('langvio.cli.os.path.exists', return_value=True)
    def test_processing_exception(self, mock_exists, mock_is_image, mock_create_pipeline, mock_logging):
        """Test exception handling during processing"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.jpg', delete=False) as f:
            self.test_image = f.name
        
        mock_pipeline = MagicMock()
        mock_pipeline.process.side_effect = Exception("Processing error")
        mock_create_pipeline.return_value = mock_pipeline
        
        with patch('langvio.cli.sys.argv', ['langvio', '--query', 'test', '--media', self.test_image]):
            result = main()
            self.assertEqual(result, 1)

    @patch('langvio.cli.sys.argv', ['langvio', '--query', 'test', '--media', 'test.jpg', '--config', 'config.yaml'])
    @patch('langvio.cli.setup_logging')
    @patch('langvio.cli.create_pipeline')
    @patch('langvio.cli.is_image_file', return_value=True)
    @patch('langvio.cli.os.path.exists', return_value=True)
    def test_config_file_argument(self, mock_exists, mock_is_image, mock_create_pipeline, mock_logging):
        """Test config file argument"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.jpg', delete=False) as f:
            self.test_image = f.name
        
        mock_pipeline = MagicMock()
        mock_pipeline.process.return_value = {
            "query": "test",
            "media_path": self.test_image,
            "media_type": "image",
            "output_path": "output.jpg",
            "explanation": "Test",
            "detections": {}
        }
        mock_pipeline.config.config = {"media": {"output_dir": "./output"}}
        mock_create_pipeline.return_value = mock_pipeline
        
        with patch('langvio.cli.sys.argv', ['langvio', '--query', 'test', '--media', self.test_image, '--config', 'config.yaml']):
            result = main()
            mock_create_pipeline.assert_called_once_with(
                config_path='config.yaml',
                llm_name=None,
                vision_name=None,
                search=False,
                search_path=None
            )

    @patch('langvio.cli.sys.argv', ['langvio', '--query', 'test', '--media', 'test.jpg', '--llm', 'qwen', '--vision', 'qwen_vlm_3b'])
    @patch('langvio.cli.setup_logging')
    @patch('langvio.cli.create_pipeline')
    @patch('langvio.cli.is_image_file', return_value=True)
    @patch('langvio.cli.os.path.exists', return_value=True)
    def test_llm_and_vision_arguments(self, mock_exists, mock_is_image, mock_create_pipeline, mock_logging):
        """Test LLM and vision processor arguments"""
        with tempfile.NamedTemporaryFile(mode='w', suffix='.jpg', delete=False) as f:
            self.test_image = f.name
        
        mock_pipeline = MagicMock()
        mock_pipeline.process.return_value = {
            "query": "test",
            "media_path": self.test_image,
            "media_type": "image",
            "output_path": "output.jpg",
            "explanation": "Test",
            "detections": {}
        }
        mock_pipeline.config.config = {"media": {"output_dir": "./output"}}
        mock_create_pipeline.return_value = mock_pipeline
        
        with patch('langvio.cli.sys.argv', ['langvio', '--query', 'test', '--media', self.test_image, '--llm', 'qwen', '--vision', 'qwen_vlm_3b']):
            result = main()
            mock_create_pipeline.assert_called_once_with(
                config_path=None,
                llm_name='qwen',
                vision_name='qwen_vlm_3b',
                search=False,
                search_path=None
            )


if __name__ == "__main__":
    unittest.main()



class TestCLISearch:
    """The --search flag runs a search instead of processing media."""

    @patch('langvio.search.SearchIndex')
    def test_search_prints_hits(self, mock_index, capsys):
        from langvio.search import SearchHit
        hit = SearchHit(text="red car in an image", score=0.8, kind="object",
                        media_path="a.jpg", media_type="image",
                        metadata={"media_name": "a.jpg"})
        mock_index.return_value.search.return_value = [hit]
        with patch('langvio.cli.sys.argv', ['langvio', '--search', 'red car']):
            assert main() == 0
        out = capsys.readouterr().out
        assert "a.jpg" in out and "red car in an image" in out
        mock_index.return_value.search.assert_called_once_with("red car", n_results=5)

    @patch('langvio.search.SearchIndex')
    def test_search_no_results(self, mock_index, capsys):
        mock_index.return_value.search.return_value = []
        with patch('langvio.cli.sys.argv', ['langvio', '--search', 'x']):
            assert main() == 0
        assert "No results" in capsys.readouterr().out
