"""Regression coverage for the dependency checker; no Rust compiler is required."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from check_architecture import violations, python_violations


class ArchitectureTests(unittest.TestCase):
    def check(self, source, filename="src/game/sample.rs"):
        with TemporaryDirectory(prefix="minimetro-architecture-") as directory:
            root = Path(directory)
            path = root / filename
            path.parent.mkdir(parents=True)
            path.write_text(source)
            return list(violations(root))

    def test_production_before_between_and_after_test_modules_is_checked(self):
        test_module = "#[cfg(test)] mod tests { use crate::presentation::input; }"
        forbidden = "use crate::platform::preferences;"
        for source in [
            forbidden + test_module,
            test_module + forbidden,
            test_module + forbidden + test_module,
            test_module + "fn live() { crate::platform::preferences::load(); }",
        ]:
            with self.subTest(source=source):
                self.assertEqual(len(self.check(source)), 1)

    def test_only_test_items_are_exempt(self):
        self.assertEqual(self.check("#[cfg(test)] mod tests { use crate::presentation::input; }"), [])
        self.assertEqual(self.check("# [ cfg ( test ) ] #[allow(unused)] mod tests { fn nested() {{}} use crate::platform::audio; }"), [])
        self.assertEqual(self.check("#[cfg(test)] fn fixture() -> Option<()> { use crate::platform::audio; None }"), [])
        self.assertEqual(self.check("#[cfg(test)] use crate::{platform::audio};"), [])
        self.assertEqual(self.check("#[cfg(test)] mod tests; use crate::game::state;"), [])
        self.assertEqual(len(self.check("#[cfg(not(test))] use crate::platform::audio;")), 1)

    def test_grouped_imports_and_multiline_paths_after_tests_are_checked(self):
        source = """
            #[cfg(test)] mod tests {}
            use crate::{game::state, platform::{audio, preferences}, presentation::input};
            fn live() { crate /* path comment */ :: application :: session :: dispatch(); }
        """
        self.assertEqual(len(self.check(source)), 3)

    def test_comments_literals_and_lifetimes_do_not_hide_production(self):
        source = r'''
            // #[cfg(test)] mod pretend { use crate::application::session; }
            /* outer { /* nested } */ use crate::application::session; */
            const TEXT: &str = "#[cfg(test)] { use crate::application::session; }";
            const RAW: &str = r###" \" } #[cfg(test)] crate::application::session "###;
            const BYTE: u8 = b'}';
            #[cfg(test)] mod tests {
                fn nested<'a>(value: &'a str) { let close = '}'; let quote = '\''; }
                const RAW: &str = r#" } "#;
                use crate::presentation::input;
            }
            fn live<'a>(value: &'a str) { crate::platform::audio::play(); }
        '''
        errors = self.check(source)
        self.assertEqual(len(errors), 1)
        self.assertIn("platform", errors[0])

    def test_composition_exemption_only_applies_to_application_assembly(self):
        source = "use crate::presentation::input;"
        self.assertEqual(self.check(source, "src/application/composition.rs"), [])
        self.assertEqual(len(self.check(source, "src/game/composition.rs")), 1)

    def test_fixture_files_are_exempt_and_layer_rules_are_preserved(self):
        source = "use crate::presentation::input;"
        self.assertEqual(self.check(source, "src/game/replacement_tests.rs"), [])
        self.assertEqual(self.check(source, "src/game/passengers/tests.rs"), [])
        self.assertEqual(len(self.check(source, "src/platform/audio.rs")), 1)
        self.assertEqual(self.check("use crate::game::state;", "src/platform/audio.rs"), [])

    def test_malformed_code_is_reported_instead_of_silently_skipped(self):
        for source in ["/* unfinished", 'r#"unfinished', "#[cfg(test)] mod tests {"]:
            with self.subTest(source=source):
                with self.assertRaises(ValueError):
                    self.check(source)


class PythonArchitectureTests(unittest.TestCase):
    def test_all_static_import_forms_enforce_the_same_boundary(self):
        for source in (
            "from minimetro_agent.runtime import training",
            "import minimetro_agent.runtime.training as training",
            "from ..runtime import training",
            "from .. import runtime",
        ):
            with self.subTest(source=source), TemporaryDirectory() as directory:
                root = Path(directory)
                path = root / "python/minimetro_agent/policy/network.py"
                path.parent.mkdir(parents=True)
                path.write_text(source)
                self.assertEqual(len(list(python_violations(root))), 1)
                path.write_text("from ..features import graph\nfrom . import config")
                self.assertEqual(list(python_violations(root)), [])


if __name__ == "__main__":
    unittest.main()
