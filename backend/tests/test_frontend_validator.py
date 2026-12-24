import json
import logging

import pytest

from app.agents.frontend_validator import (
    extract_import_specifiers,
    fix_unambiguous_relative_imports,
    normalize_frontend_plan_path,
    validate_frontend_project,
)


def _valid_react_vite_files() -> dict[str, str]:
    return {
        "package.json": json.dumps(
            {
                "name": "taskflow",
                "scripts": {"dev": "vite", "build": "vite build"},
                "dependencies": {"react": "^18.2.0", "axios": "^1.6.0"},
                "devDependencies": {"vite": "^5.0.0", "@vitejs/plugin-react": "^4.2.0"},
            }
        ),
        "vite.config.js": "import { defineConfig } from 'vite';\nexport default defineConfig({});",
        "index.html": '<!doctype html><html><body><div id="root"></div><script type="module" src="/src/main.jsx"></script></body></html>',
        "src/index.css": "body { margin: 0; }",
        "src/data.json": '{"version": 1}',
        "src/services/UserService.js": "import axios from 'axios';\nexport const listUsers = () => axios.get('/api/users');",
        "src/components/TaskList/index.jsx": (
            "import React from 'react';\n"
            "import { listUsers } from '../../services/UserService';\n"
            "export default function TaskList() { return <div />; }\n"
        ),
        "src/App.jsx": (
            "import TaskList from './components/TaskList';\n"
            "import data from './data.json';\n"
            "export default function App() { return <TaskList data={data} />; }\n"
        ),
        "src/main.jsx": (
            "import React from 'react';\n"
            "import './index.css';\n"
            "import App from './App.jsx';\n"
            "export const root = App;\n"
        ),
    }


def test_validate_frontend_project_accepts_valid_react_vite_project():
    result = validate_frontend_project(_valid_react_vite_files(), "react")

    assert result.is_valid is True
    assert result.errors == []
    assert result.warnings == []


def test_validate_frontend_project_accepts_valid_vue_cra_and_angular():
    vue_files = {
        "package.json": json.dumps(
            {
                "name": "vue-app",
                "scripts": {"dev": "vite"},
                "dependencies": {"vue": "^3.4.0"},
                "devDependencies": {"vite": "^5.0.0", "@vitejs/plugin-vue": "^5.0.0"},
            }
        ),
        "index.html": '<html><body><div id="app"></div><script type="module" src="/src/main.js"></script></body></html>',
        "src/services/api.js": "export const getItems = () => [];",
        "src/components/ItemList.vue": (
            "<template><div><!-- import Fake from './missing' --></div></template>\n"
            "<script setup>\nimport { getItems } from '../services/api';\n</script>\n"
        ),
        "src/App.vue": (
            "<template><ItemList /></template>\n"
            "<script setup>\nimport ItemList from './components/ItemList.vue';\n</script>\n"
        ),
        "src/main.js": "import { createApp } from 'vue';\nimport App from './App.vue';\ncreateApp(App).mount('#app');",
    }
    vue_res = validate_frontend_project(vue_files, "vue")
    assert vue_res.is_valid is True
    assert vue_res.errors == []

    cra_files = {
        "package.json": json.dumps(
            {
                "name": "cra-app",
                "dependencies": {"react": "^18.2.0", "react-scripts": "5.0.1"},
                "scripts": {"start": "react-scripts start", "build": "react-scripts build"},
            }
        ),
        "public/index.html": "<html><body><div id='root'></div></body></html>",
        "src/App.js": "export default function App() { return null; }",
        "src/index.js": "import App from './App';\nexport default App;",
    }
    cra_res = validate_frontend_project(cra_files, "react")
    assert cra_res.is_valid is True
    assert cra_res.errors == []

    angular_files = {
        "package.json": json.dumps(
            {
                "name": "ng-app",
                "scripts": {"start": "ng serve", "build": "ng build"},
                "dependencies": {"@angular/core": "^17.0.0"},
                "devDependencies": {"@angular/cli": "^17.0.0"},
            }
        ),
        "src/index.html": "<html><body><app-root></app-root></body></html>",
        "src/app/app.component.ts": "export class AppComponent {}",
        "src/main.ts": "import { AppComponent } from './app/app.component';",
    }
    ng_res = validate_frontend_project(angular_files, "angular")
    assert ng_res.is_valid is True
    assert ng_res.errors == []


def test_real_world_broken_relative_import_is_attributed_to_task_list_index():
    files = _valid_react_vite_files()
    files["src/components/TaskList/index.jsx"] = (
        "import React from 'react';\n"
        "import { listUsers } from '../services/UserService';\n"
        "export default function TaskList() { return <div />; }\n"
    )

    result = validate_frontend_project(files, "react")

    assert result.is_valid is False
    assert len(result.errors) == 1
    err = result.errors[0]
    assert err.file_path == "src/components/TaskList/index.jsx"
    assert "../services/UserService" in err.message
    assert "src/components/services/UserService" in err.message


def test_import_validator_catches_escape_case_mismatch_css_and_static_dynamic_import():
    files = _valid_react_vite_files()
    files["src/App.jsx"] = (
        "import badEscape from '../../outside';\n"
        "import badCase from './services/userservice';\n"
        "import './missing.css';\n"
        "const Lazy = () => import('./pages/MissingPage');\n"
        "export default function App() { return Lazy; }\n"
    )

    result = validate_frontend_project(files, "react")

    assert result.is_valid is False
    messages = [err.message for err in result.errors]
    assert any("escapes" in m and "../../outside" in m for m in messages)
    assert any("casing" in m and "src/services/UserService.js" in m for m in messages)
    assert any("./missing.css" in m for m in messages)
    assert any("./pages/MissingPage" in m for m in messages)


def test_import_extraction_avoids_false_positives_on_urls_comments_templates_and_dynamic():
    code = """
import React from 'react';
import { listUsers } from '../../services/UserService';

const apiUrl = "http://x.com/a";
const httpsUrl = 'https://example.com/foo/bar';
// import CommentedSingle from './does-not-exist-line';
/*
  import CommentedBlock from './does-not-exist-block';
  require('./also-commented');
*/
const docExample = `import TemplateFake from './missing-in-template'`;
const interpExample = `prefix ${name} import InterpFake from './missing-interp' ${`nested ${x}`}`;
const dynVar = (pageName) => import(pageName);
const dynTemplate = (pageName) => import(`./pages/${pageName}.jsx`);
const regexTest = /https?:\\/\\/['"]/;

export { apiUrl, httpsUrl, docExample, interpExample, dynVar, dynTemplate, regexTest };
"""
    specifiers = extract_import_specifiers("src/components/TaskList/index.jsx", code)
    assert specifiers == ["react", "../../services/UserService"]

    files = _valid_react_vite_files()
    files["src/components/TaskList/index.jsx"] = code
    result = validate_frontend_project(files, "react")
    assert result.is_valid is True
    assert result.errors == []


def test_alias_and_ambiguous_tooling_produce_warnings_without_blocking():
    files = _valid_react_vite_files()
    files["package.json"] = json.dumps({"name": "custom-frontend", "scripts": {"build": "esbuild src/main.jsx"}})
    files["src/App.jsx"] = (
        "import api from '@/services/UserService';\n"
        "import pkg from '@mui/material';\n"
        "export default function App() { return [api, pkg]; }\n"
    )

    result = validate_frontend_project(files, "react")

    assert result.is_valid is True
    assert result.errors == []
    assert len(result.warnings) == 2
    warning_msgs = [w.message for w in result.warnings]
    assert any("@/services/UserService" in m for m in warning_msgs)
    assert any("Could not identify a standard build tool" in m for m in warning_msgs)


def test_tsconfig_alias_resolves_when_configured():
    files = _valid_react_vite_files()
    files["tsconfig.json"] = json.dumps(
        {"compilerOptions": {"paths": {"@/*": ["src/*"]}}}
    )
    files["src/App.jsx"] = (
        "import { listUsers } from '@/services/UserService';\n"
        "export default function App() { return listUsers; }\n"
    )

    result = validate_frontend_project(files, "react")
    assert result.is_valid is True
    assert result.warnings == []


def test_package_entry_coherence_errors():
    # 1. react-scripts in package.json with Vite entry files
    cra_mismatch = _valid_react_vite_files()
    cra_mismatch["package.json"] = json.dumps(
        {
            "name": "bad-cra",
            "dependencies": {"react": "^18.2.0", "react-scripts": "5.0.1"},
            "scripts": {"start": "react-scripts start"},
        }
    )
    res_cra = validate_frontend_project(cra_mismatch, "react")
    assert res_cra.is_valid is False
    assert res_cra.errors[0].file_path == "package.json"
    assert "react-scripts" in res_cra.errors[0].message

    # 2. Conflict vite + react-scripts
    conflict = _valid_react_vite_files()
    conflict["package.json"] = json.dumps(
        {
            "name": "conflict",
            "dependencies": {"react-scripts": "5.0.1"},
            "devDependencies": {"vite": "^5.0.0"},
        }
    )
    res_conflict = validate_frontend_project(conflict, "react")
    assert res_conflict.is_valid is False
    assert res_conflict.errors[0].file_path == "package.json"
    assert "Conflicting build tools" in res_conflict.errors[0].message

    # 3. Vite index.html referencing missing script
    bad_html = _valid_react_vite_files()
    bad_html["index.html"] = '<html><body><script type="module" src="/src/main.tsx"></script></body></html>'
    res_html = validate_frontend_project(bad_html, "react")
    assert res_html.is_valid is False
    assert res_html.errors[0].file_path == "index.html"
    assert "src/main.tsx" in res_html.errors[0].message

    # 4. Vite missing index.html
    missing_html = _valid_react_vite_files()
    del missing_html["index.html"]
    res_missing = validate_frontend_project(missing_html, "react")
    assert res_missing.is_valid is False
    assert any("index.html" in e.message for e in res_missing.errors)

    # 5. Angular minimal missing src/main.ts
    ng_missing = {
        "package.json": json.dumps({"name": "ng", "devDependencies": {"@angular/cli": "^17.0.0"}}),
        "src/index.html": "<html></html>",
    }
    res_ng = validate_frontend_project(ng_missing, "angular")
    assert res_ng.is_valid is False
    assert any("src/main.ts" in e.message for e in res_ng.errors)


def test_normalize_frontend_plan_path_strips_prefix_and_rejects_unsafe():
    assert normalize_frontend_plan_path("frontend/src/App.jsx") == "src/App.jsx"
    assert normalize_frontend_plan_path("Frontend/package.json") == "package.json"
    assert normalize_frontend_plan_path("frontend/frontend/src/main.jsx") == "src/main.jsx"

    with pytest.raises(ValueError):
        normalize_frontend_plan_path("frontend/../escape.js")

    with pytest.raises(ValueError):
        normalize_frontend_plan_path("frontend/")


def test_validate_frontend_project_flags_frontend_prefix_as_safety_net():
    files = _valid_react_vite_files()
    files["frontend/src/Extra.jsx"] = "export default function Extra() { return null; }"

    result = validate_frontend_project(files, "react")

    assert result.is_valid is False
    assert any(
        e.file_path == "frontend/src/Extra.jsx" and "frontend/" in e.message
        for e in result.errors
    )


def test_fix_unambiguous_relative_imports_rewrites_real_world_broken_paths(caplog):
    files = _valid_react_vite_files()
    del files["src/components/TaskList/index.jsx"]
    files["src/components/TaskForm.jsx"] = "export default function TaskForm() { return <form />; }"
    files["src/components/TaskList.jsx"] = (
        "import TaskForm from '../../components/TaskForm';\n"
        "import { listUsers } from '../services/UserService';\n"
        "export default function TaskList() { return <TaskForm />; }\n"
    )
    files["src/components/TaskPanel/index.jsx"] = (
        "import { listUsers } from '../services/UserService';\n"
        "export default function TaskPanel() { return listUsers(); }\n"
    )
    files["src/App.jsx"] = (
        "import TaskList from '../components/TaskList';\n"
        "import TaskPanel from '../../components/TaskPanel';\n"
        "export default function App() { return [<TaskList />, <TaskPanel />]; }\n"
    )

    with caplog.at_level(logging.INFO, logger="app.agents.frontend_validator"):
        fixed, rewrites = fix_unambiguous_relative_imports(files)

    assert len(rewrites) == 4
    assert "import TaskForm from './TaskForm';" in fixed["src/components/TaskList.jsx"]
    assert "import { listUsers } from '../services/UserService';" in fixed["src/components/TaskList.jsx"]
    assert "import { listUsers } from '../../services/UserService';" in fixed["src/components/TaskPanel/index.jsx"]
    assert "import TaskList from './components/TaskList';" in fixed["src/App.jsx"]
    assert "import TaskPanel from './components/TaskPanel';" in fixed["src/App.jsx"]
    assert "Deterministic import rewrite:" in caplog.text

    # Revalidation passes cleanly with zero errors
    revalidated = validate_frontend_project(fixed, "react")
    assert revalidated.is_valid is True
    assert revalidated.errors == []


def test_fix_unambiguous_relative_imports_keeps_index_css_by_filename_not_parent():
    files = _valid_react_vite_files()
    files["src/components/X.jsx"] = (
        "import './index.css';\n"
        "export default function X() { return <div />; }\n"
    )
    # Even with src/components/TaskList/index.jsx present, './index.css' matches ONLY src/index.css
    fixed, rewrites = fix_unambiguous_relative_imports(files)

    assert len(rewrites) == 1
    assert "import '../index.css';" in fixed["src/components/X.jsx"]
    assert validate_frontend_project(fixed, "react").is_valid is True


def test_fix_unambiguous_relative_imports_only_rewrites_specifier_not_identical_strings():
    files = _valid_react_vite_files()
    files["src/components/TaskForm.jsx"] = "export default function TaskForm() { return <form />; }"
    files["src/components/TaskList.jsx"] = (
        "import TaskForm from '../../components/TaskForm';\n"
        "// import TaskForm from '../../components/TaskForm';\n"
        "/* '../../components/TaskForm' */\n"
        "const label = \"Path was '../../components/TaskForm'\";\n"
        "const raw = '../../components/TaskForm';\n"
        "const tpl = `template ../../components/TaskForm`;\n"
        "export default function TaskList() { return [label, raw, tpl, <TaskForm />]; }\n"
    )

    fixed, rewrites = fix_unambiguous_relative_imports(files)
    assert len(rewrites) == 1

    rewritten = fixed["src/components/TaskList.jsx"]
    assert "import TaskForm from './TaskForm';" in rewritten
    assert "// import TaskForm from '../../components/TaskForm';" in rewritten
    assert "/* '../../components/TaskForm' */" in rewritten
    assert "const label = \"Path was '../../components/TaskForm'\";" in rewritten
    assert "const raw = '../../components/TaskForm';" in rewritten
    assert "const tpl = `template ../../components/TaskForm`;" in rewritten


def test_fix_unambiguous_relative_imports_skips_ambiguous_self_and_type_mismatches():
    files = _valid_react_vite_files()
    # Ambiguous: both src/components/Widget.jsx and src/pages/Widget.jsx
    files["src/components/Widget.jsx"] = "export default function Widget() { return null; }"
    files["src/pages/Widget.jsx"] = "export default function Widget() { return null; }"
    # Ambiguous across file vs folder/index.*
    files["src/components/Card.jsx"] = "export default function Card() { return null; }"
    files["src/pages/Card/index.jsx"] = "export default function Card() { return null; }"
    # Unique styles.css (must NOT satisfy '../styles.js' or '../styles')
    files["src/styles.css"] = "body { margin: 0; }"
    # Unique helper.js (must NOT satisfy '../helper.css')
    files["src/helper.js"] = "export const h = 1;"
    # Self-import case: TaskForm.jsx imports '../TaskForm' (only file named TaskForm)
    files["src/components/TaskForm.jsx"] = (
        "import SelfRef from '../TaskForm';\n"
        "export default function TaskForm() { return SelfRef; }\n"
    )
    files["src/App.jsx"] = (
        "import Widget from '../Widget';\n"
        "import Card from '../Card';\n"
        "import BadCssAsJs from './sub/styles.js';\n"
        "import BadExtensionlessCss from './sub/styles';\n"
        "import './sub/helper.css';\n"
        "export default function App() { return [Widget, Card, BadCssAsJs, BadExtensionlessCss]; }\n"
    )

    fixed, rewrites = fix_unambiguous_relative_imports(files)

    assert rewrites == []
    assert fixed == files
    assert validate_frontend_project(fixed, "react").is_valid is False
