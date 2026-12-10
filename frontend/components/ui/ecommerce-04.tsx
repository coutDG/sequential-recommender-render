"use client";

// Adapted from Hirael E-commerce 4 by Mohammad Shehadeh (MIT).
import {useEffect, useRef, useState} from "react";
import Link from "next/link";
import {Search, ImageOff, ShoppingBag, SlidersHorizontal, X} from "lucide-react";

type Product = {asin: string; title: string; brand: string | null; dataset_price: string | null; image_url: string | null};
const storageKey = "uk-storefront-history";
const price = (p: Product) => p.dataset_price?.trim() ? Number(p.dataset_price) : NaN;
const currency = new Intl.NumberFormat("en-GB", {style:"currency",currency:"GBP"});

function ProductImage({product}: {product: Product}) {
  const [status, setStatus] = useState<"loading" | "ready" | "failed">(
    product.image_url ? "loading" : "failed"
  );
  return <div className="product-image">
    {status === "loading" && <div className="image-skeleton" aria-hidden="true"/>}
    {status === "failed" && <div className="placeholder"><ImageOff size={24} aria-hidden="true"/>Sorry NO api money for this haha</div>}
    {product.image_url && status !== "failed" && <img
      className={status === "ready" ? "photo-ready" : "photo-pending"}
      src={product.image_url} alt={status === "ready" ? product.title : ""}
      loading="lazy" decoding="async"
      ref={image => {if (image?.complete && image.naturalWidth > 0) setStatus("ready");}}
      onLoad={() => setStatus("ready")} onError={() => setStatus("failed")}
    />}
  </div>;
}

function LoadingCards({count = 6}: {count?: number}) {
  return <div className="products grid gap-5" aria-hidden="true">
    {Array.from({length: count}, (_, i) => <div className="card loading-card" key={i}>
      <div className="product-image image-skeleton"/>
      <div className="card-body"><div className="loading-line"/><div className="loading-line short"/></div>
    </div>)}
  </div>;
}

export default function Ecommerce04() {
  const [history, setHistory] = useState<string[] | null>(null);
  const [products, setProducts] = useState<Product[]>([]);
  const [query, setQuery] = useState("");
  const [catalogueResults, setCatalogueResults] = useState<Product[]>([]);
  const [searchLoading, setSearchLoading] = useState(false);
  const [searchError, setSearchError] = useState("");
  const search = query.trim();
  const searching = search.length >= 2;
  const [brand, setBrand] = useState("");
  const [sort, setSort] = useState("");
  const [withPhoto, setWithPhoto] = useState(false);
  const [withPrice, setWithPrice] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");
  const [retry, setRetry] = useState(0);
  const [active, setActive] = useState<Product | null>(null);

  const dialog = useRef<HTMLDialogElement>(null);
  const [description, setDescription] = useState<string | null>(null);
  const [related, setRelated] = useState<Product[]>([]);
  const [relatedLoading, setRelatedLoading] = useState(false);
  const [relatedError, setRelatedError] = useState(false);

  useEffect(() => {
    if (!active || !history) return;
    const element = dialog.current;
    if (element && !element.open) element.showModal();
    if (element) element.scrollTop = 0;
    const controller = new AbortController();
    setDescription(null);
    setRelated([]);
    setRelatedLoading(true);
    setRelatedError(false);
    fetch("/api/product-details/" + active.asin, {signal: controller.signal})
      .then(res => res.ok ? res.json() : null)
      .then(data => {if (!controller.signal.aborted) setDescription(data?.description ?? null);})
      .catch(() => {});
    fetch("/api/recommend", {
      method: "POST", headers: {"Content-Type": "application/json"},
      body: JSON.stringify({product_ids: history}), signal: controller.signal,
    }).then(async res => {
      const data = await res.json();
      if (!res.ok || !Array.isArray(data.recommendations)) throw new Error("Unavailable");
      if (!controller.signal.aborted) setRelated(data.recommendations.filter((p: Product) => p.asin !== active.asin));
    }).catch(() => {if (!controller.signal.aborted) setRelatedError(true);})
      .finally(() => {if (!controller.signal.aborted) setRelatedLoading(false);});
    return () => controller.abort();
  }, [active, history, retry]);

  useEffect(() => {
    try {
      const saved: unknown = JSON.parse(localStorage.getItem(storageKey) ?? "[]");
      setHistory(Array.isArray(saved) ? saved.filter((id): id is string => typeof id === "string" && /^[A-Z0-9]{10}$/.test(id)).slice(-10) : []);
    } catch { setHistory([]); }
  }, []);

  useEffect(() => {
    const controller = new AbortController();
    setLoading(true);
    setError("");
    fetch("/api/recommend", {method:"POST", headers:{"Content-Type":"application/json"},
      body:JSON.stringify({product_ids: []}), signal:controller.signal})
      .then(async res => {
        const data = await res.json();
        if (!res.ok || !Array.isArray(data.recommendations)) throw new Error(data.error || "Could not load products.");
        if (!controller.signal.aborted) setProducts(data.recommendations);
      })
      .catch((e: Error) => { if (!controller.signal.aborted) setError(e.message); })
      .finally(() => { if (!controller.signal.aborted) setLoading(false); });
    return () => controller.abort();
  }, [retry]);

  useEffect(() => {
    if (!searching) return;
    const controller = new AbortController();
    setSearchLoading(true);
    setSearchError("");
    setCatalogueResults([]);
    const timer = window.setTimeout(async () => {
      try {
        const res = await fetch("/api/search?q=" + encodeURIComponent(search), {signal: controller.signal});
        const data = await res.json();
        if (!res.ok || !Array.isArray(data.products)) throw new Error(data.error ?? "Search unavailable.");
        if (!controller.signal.aborted) setCatalogueResults(data.products);
      } catch (e) {
        if (!controller.signal.aborted) setSearchError(e instanceof Error ? e.message : "Search unavailable.");
      } finally {
        if (!controller.signal.aborted) setSearchLoading(false);
      }
    }, 300);
    return () => {window.clearTimeout(timer); controller.abort();};
  }, [search, searching, retry]);

  function updateHistory(next: string[]) {
    setHistory(next);
    try { localStorage.setItem(storageKey, JSON.stringify(next)); } catch { /* session still works */ }
  }
  function openProduct(product: Product) {
    setActive(product);
    updateHistory([...(history ?? []), product.asin].slice(-10));
  }
  const displayed = searching ? catalogueResults : products;
  const busy = searching ? searchLoading : loading;
  const notice = searching ? searchError : error;
  const brands = [...new Set(displayed.flatMap(p => p.brand ? [p.brand] : []))].sort();
  const visible = displayed.filter(p =>
    (!brand || p.brand === brand) && (!withPhoto || p.image_url) &&
    (!withPrice || Number.isFinite(price(p))));
  if (sort) visible.sort((a,b) => {
    const x = price(a), y = price(b);
    if (!Number.isFinite(x)) return Number.isFinite(y) ? 1 : 0;
    if (!Number.isFinite(y)) return -1;
    return sort === "low" ? x-y : y-x;
  });
  const reset = () => {setQuery(""); setBrand(""); setSort(""); setWithPhoto(false); setWithPrice(false);};

  return <div className="shell">
    <header className="bar"><div className="bar-inner">
      <nav aria-label="Main navigation" className="site-nav">
        <Link className="wordmark" href="/" aria-current="page"><ShoppingBag size={20} aria-hidden="true"/> Browse</Link>
        <Link className="nav-tab" href="/know-how">Know How</Link>
      </nav>
      <span className="region">United Kingdom</span>
    </div></header>
    <main className="content">
      <div className="intro">
        <h1>Find your next find.</h1>
        <p>Explore UK products and see what goes with your latest pick.</p>
      </div>
      <div className="layout grid gap-8">
        <aside className="filters" aria-label="Product filters">
          <div className="filter-head"><h2><SlidersHorizontal size={17} aria-hidden="true"/> Filters</h2><button onClick={reset}>Reset</button></div>
          <label>Brand<select value={brand} onChange={e => setBrand(e.target.value)}><option value="">All brands</option>{brands.map(b => <option key={b}>{b}</option>)}</select></label>
          <label className="check"><input type="checkbox" checked={withPhoto} onChange={e => setWithPhoto(e.target.checked)}/> With image URLs</label>
          <label className="check"><input type="checkbox" checked={withPrice} onChange={e => setWithPrice(e.target.checked)}/> With listed prices</label>
          {Boolean(history?.length) && <button className="clear" onClick={() => {setActive(null); reset(); updateHistory([]);}}>Clear browsing history</button>}
        </aside>
        <section aria-labelledby="collection">
          <div className="heading"><h2 id="collection">{searching ? "Search results" : "Popular products"}</h2><span aria-live="polite">{busy ? "Loading…" : `${visible.length} products`}</span></div>
          <div className="toolbar">
            <label className="search"><Search size={18} aria-hidden="true"/><input aria-label="Search UK catalogue" placeholder="Search UK catalogue" maxLength={100} value={query} onChange={e => {setQuery(e.target.value); setBrand("");}}/></label>
            <select aria-label="Sort products" value={sort} onChange={e => setSort(e.target.value)}><option value="">Recommended order</option><option value="low">Price: low to high</option><option value="high">Price: high to low</option></select>
          </div>
          {notice && <div role="alert" className="notice">{notice} <button onClick={() => setRetry(n => n+1)}>Retry</button></div>}
          {busy && !displayed.length && <LoadingCards/>}
          {!busy && !notice && !visible.length && <div className="notice">No products match these filters. <button onClick={reset}>Clear filters</button></div>}
          <div className="products grid gap-5" aria-busy={busy}>
            {visible.map(p => <article key={p.asin} className="card">
              <button className="image-button" aria-label={`Explore products related to ${p.title}`} onClick={() => openProduct(p)}><ProductImage key={p.image_url ?? p.asin} product={p}/></button>
              <div className="card-body">
                {p.brand && <div className="brand">{p.brand}</div>}
                <h3 title={p.title}><button onClick={() => openProduct(p)}>{p.title}</button></h3>
                {Number.isFinite(price(p)) && <div className="price" title="Price from the catalogue snapshot">{currency.format(price(p))}</div>}
                <a href={`https://www.amazon.co.uk/dp/${p.asin}`} target="_blank" rel="noopener noreferrer">View on Amazon</a>
              </div>
            </article>)}
          </div>
        </section>
      </div>
    </main>
    <dialog ref={dialog} className="detail-dialog" aria-labelledby="detail-title" onClose={() => setActive(null)}>
      {active && <>
        <div className="detail-top"><button autoFocus onClick={() => dialog.current?.close()}><X size={18} aria-hidden="true"/> Close details</button></div>
        <div className="detail-overview">
          <ProductImage key={active.asin} product={active}/>
          <div className="detail-copy">
            <div className="brand">{active.brand}</div>
            <h2 id="detail-title">{active.title}</h2>
            {Number.isFinite(price(active)) && <div className="price" title="Price from the catalogue snapshot">{currency.format(price(active))}</div>}
            <h3>Description</h3>
            <p>{description ?? "No description available in the catalogue."}</p>
            <a className="detail-link" href={`https://www.amazon.co.uk/dp/${active.asin}`} target="_blank" rel="noopener noreferrer">View on Amazon</a>
          </div>
        </div>
        <section className="related" aria-labelledby="related-title" aria-busy={relatedLoading}>
          <h2 id="related-title">Recommended products</h2>
          {relatedLoading && <><p role="status">Finding recommendations…</p><LoadingCards count={3}/></>}
          {relatedError && <p role="alert">Recommendations are unavailable. <button onClick={() => setRetry(r => r + 1)}>Retry</button></p>}
          {!relatedLoading && !relatedError && !related.length && <p>No related products found.</p>}
          <div className="products grid gap-5">
            {related.map(p => <article key={p.asin} className="card">
              <button className="image-button" aria-label={`View details for ${p.title}`} onClick={() => openProduct(p)}><ProductImage key={p.image_url ?? p.asin} product={p}/></button>
              <div className="card-body">
                {p.brand && <div className="brand">{p.brand}</div>}
                <h3><button onClick={() => openProduct(p)}>{p.title}</button></h3>
                {Number.isFinite(price(p)) && <div className="price">{currency.format(price(p))}</div>}
                <a href={`https://www.amazon.co.uk/dp/${p.asin}`} target="_blank" rel="noopener noreferrer">View on Amazon</a>
              </div>
            </article>)}
          </div>
        </section>
      </>}
    </dialog>
  </div>;
}
