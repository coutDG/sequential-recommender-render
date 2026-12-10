const backend = process.env.RECOMMENDER_URL ?? "https://sequential-recommender-render.onrender.com";

export async function GET(request: Request) {
  const query = new URL(request.url).searchParams.get("q")?.trim() ?? "";
  if (query.length < 2 || query.length > 100) return Response.json({products: []});
  try {
    const url = new URL("/products", backend);
    url.searchParams.set("q", query);
    const response = await fetch(url, {cache: "no-store", signal: AbortSignal.timeout(100_000)});
    if (!response.ok) throw new Error("Search unavailable");
    return Response.json(await response.json());
  } catch {
    return Response.json({error: "Catalogue search is unavailable. Try again shortly."}, {status: 503});
  }
}
