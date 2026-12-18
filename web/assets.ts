declare const __OFFLINE_ASSETS__: Record<string, unknown> | null;
const assets = __OFFLINE_ASSETS__;
export const offline = assets !== null;
export function photo(id: string) {
  const key = "cases/" + id + ".jpg";
  return assets ? String(assets[key]) : "./" + key;
}
export async function dataFile(key: string) {
  if (assets) return assets[key] as any;
  const response = await fetch("./" + key);
  if (!response.ok) throw Error("Could not load " + key);
  return response.json();
}
