import { defineConfig, globalIgnores } from "eslint/config";
import nextVitals from "eslint-config-next/core-web-vitals";
import nextTs from "eslint-config-next/typescript";

export default defineConfig([
  ...nextVitals,
  ...nextTs,
  globalIgnores([".next/**", ".next_preview/**", ".next_design/**", ".next_conversation/**", ".next_conversation_final/**", ".next_consent/**", ".next_pdf/**", ".next_i18n*/**", ".next_multimode*/**", "out/**", "build/**", "next-env.d.ts"]),
]);
