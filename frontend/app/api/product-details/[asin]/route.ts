import { existsSync } from "node:fs";
import { resolve } from "node:path";
import { DatabaseSync } from "node:sqlite";

export const runtime = "nodejs";

export async function GET(_request: Request, context: { params: Promise<{ asin: string }> }) {
  const { asin } = await context.params;
  if (!/^[A-Z0-9]{10}$/.test(asin)) return Response.json({description: null}, {status: 400});
  const path = process.env.DESCRIPTIONS_DB ?? resolve(process.cwd(), "../artifacts/product_descriptions.db");
  if (!existsSync(path)) return Response.json({description: null});
  const db = new DatabaseSync(path, {readOnly: true});
  try {
    const row = db.prepare("SELECT description FROM descriptions WHERE asin = ?").get(asin);
    return Response.json({description: row?.description ?? null});
  } finally { db.close(); }
}
