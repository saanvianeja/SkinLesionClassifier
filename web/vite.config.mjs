import { defineConfig } from "vite";
import { viteSingleFile } from "vite-plugin-singlefile";
import { readFileSync, readdirSync } from "node:fs";

export default defineConfig(({ mode }) => {
  const offline = mode === "offline";
  const assets = {};
  if (offline) {
    for (const dir of ["", "cases/"]) {
      for (const name of readdirSync("public/" + dir)) {
        const key = dir + name;
        if (name.endsWith(".json"))
          assets[key] = JSON.parse(readFileSync("public/" + key, "utf8"));
        if (name.endsWith(".jpg"))
          assets[key] =
            "data:image/jpeg;base64," +
            readFileSync("public/" + key).toString("base64");
      }
    }
  }
  return {
    server: { proxy: { "/api": "http://127.0.0.1:8765" } },
    define: { __OFFLINE_ASSETS__: JSON.stringify(offline ? assets : null) },
    plugins: offline ? [viteSingleFile()] : [],
    build: { outDir: offline ? "offline" : "dist", copyPublicDir: !offline },
  };
});
