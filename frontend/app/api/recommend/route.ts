const backend = process.env.RECOMMENDER_URL ?? "https://sequential-recommender-render.onrender.com";

export async function POST(request: Request) {
  try {
    const body = await request.json();
    const ids = body?.product_ids;
    if (!Array.isArray(ids) || ids.length > 10 || ids.some(id => typeof id !== "string" || !/^[A-Z0-9]{10}$/.test(id))) {
      return Response.json({error: "Invalid browsing history."}, {status: 400});
    }
    const response = await fetch(new URL("/recommend", backend), {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({product_ids: ids, top_k: 20}),
      signal: AbortSignal.timeout(100_000), cache: "no-store",
    });
    if (!response.ok) throw new Error("Backend unavailable");
    return Response.json(await response.json());
  } catch {
    return Response.json({error: "Recommendations are unavailable. Try again shortly."}, {status: 503});
  }
}
