import Link from "next/link";
import { GitFork, Layers, Search, ShoppingBag, Sparkles } from "lucide-react";

export const metadata = {title: "Know How | UK Product Discovery"};

const channels = [
  {name: "SASRec", icon: Layers, detail: "A frozen session model turns up to 10 recent product views into a 64-dimensional vector. Qdrant uses it to find products shoppers are likely to view next."},
  {name: "Co-visitation", icon: GitFork, detail: "Products viewed together in training sessions become neighbours. Each product has up to 20 stored neighbours, and more recent views carry more weight."},
  {name: "Semantic search", icon: Sparkles, detail: "Qdrant finds products with similar titles, brands, and descriptions by comparing 128-dimensional text embeddings to the last viewed product."},
];

export default function KnowHow() {
  return <>
    <header className="bar"><div className="bar-inner">
      <nav className="site-nav" aria-label="Main navigation">
        <Link className="wordmark" href="/"><ShoppingBag size={20} aria-hidden="true"/> Browse</Link>
        <Link className="nav-tab" href="/know-how" aria-current="page">Know How</Link>
      </nav>
      <span className="region">United Kingdom</span>
    </div></header>
    <main className="content architecture">
      <div className="intro">
        <h1>How recommendations work</h1>
        <p>Three retrieval channels find candidates. A single ranker decides which products appear first.</p>
      </div>
      <section className="architecture-node">
        <h2>Recent product views</h2>
        <p>Opening a product sends up to your last 10 viewed ASINs to the FastAPI backend on Render.</p>
      </section>
      <div className="architecture-connector" aria-hidden="true"/>
      <section aria-labelledby="retrieval">
        <h2 id="retrieval" className="architecture-label">Candidate retrieval</h2>
        <div className="architecture-channels">
          {channels.map(({name, icon: Icon, detail}) => <article className="architecture-node" key={name}>
            <Icon size={22} aria-hidden="true"/>
            <h3>{name}</h3><p>{detail}</p>
          </article>)}
        </div>
      </section>
      <div className="architecture-connector" aria-hidden="true"/>
      <section className="architecture-node">
        <h2>LightGBM ranking</h2>
        <p>The backend merges duplicate candidates and ranks them using each channel’s rank, how many channels found the product, and its reciprocal rank fusion score.</p>
      </section>
      <div className="architecture-connector" aria-hidden="true"/>
      <section className="architecture-node">
        <h2>Recommended products</h2>
        <p>The top 20 are enriched with titles, prices, and available image URLs from SQLite. Popular products fill empty sessions or gaps when there are too few candidates.</p>
      </section>
      <section className="architecture-note">
        <Search size={20} aria-hidden="true"/>
        <div><h2>Catalogue search</h2><p>The search bar matches names, brands, and ASINs across the UK catalogue. Open a result to see its recommendations.</p></div>
      </section>
    </main>
  </>;
}
