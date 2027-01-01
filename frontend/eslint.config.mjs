import js from "@eslint/js";
import globals from "globals";
import tseslint from "typescript-eslint";

export default tseslint.config(
  js.configs.recommended,
  ...tseslint.configs.recommended,
  {
    files: ["v4/**/*.js"],
    languageOptions: { sourceType: "script", globals: globals.browser },
  },
  { ignores: ["node_modules/**", ".next/**"] },
);
