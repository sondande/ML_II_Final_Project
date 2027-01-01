import js from "@eslint/js";
import globals from "globals";

export default [
  { ignores: ["web/vendor/", "notebooks/", "docs/", ".venv/"] },
  js.configs.recommended,
  { files: ["web/js/**/*.js"], languageOptions: { globals: { ...globals.browser, ...globals.worker } } },
  { files: ["web/sw.js"], languageOptions: { globals: globals.serviceworker } },
  { files: ["web/test/**", "web/tools/**"], languageOptions: { globals: globals.node } },
  { rules: { eqeqeq: "error", "no-var": "error", "prefer-const": "error" } },
];
