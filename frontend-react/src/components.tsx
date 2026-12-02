import type { ReactNode } from "react";
import {
  Activity,
  ArrowDownRight,
  ArrowUpRight,
  BarChart3,
  Boxes,
  ChartNoAxesCombined,
  ChevronDown,
  CircleHelp,
  Clock3,
  Cpu,
  Gauge,
  LayoutDashboard,
  LoaderCircle,
  LogOut,
  Menu,
  RefreshCw,
  Snowflake,
  Thermometer,
  X,
} from "lucide-react";
import type { Health, PageId } from "./types";

const navigation: { id: PageId; label: string; icon: typeof LayoutDashboard; hint: string }[] = [
  { id: "overview", label: "Overview", icon: LayoutDashboard, hint: "System summary" },
  { id: "monitoring", label: "Live Monitoring", icon: Activity, hint: "Sensor observations" },
  { id: "prediction", label: "Temperature Prediction", icon: Thermometer, hint: "Forecast from actuals" },
  { id: "history", label: "Historical Analytics", icon: ChartNoAxesCombined, hint: "Sensor history" },
  { id: "performance", label: "Model Performance", icon: BarChart3, hint: "Validation results" },
];

const titleByPage: Record<PageId, { title: string; subtitle: string }> = {
  overview: { title: "Overview", subtitle: "Cooling system summary from the latest dataset observations." },
  monitoring: { title: "Live Monitoring", subtitle: "Latest available observations. This backend does not provide live telemetry." },
  prediction: { title: "Temperature Prediction", subtitle: "Run the ANN and direct horizon models using the latest actual readings." },
  history: { title: "Historical Analytics", subtitle: "Explore historical inlet, outlet, and power aggregates." },
  performance: { title: "Model Performance", subtitle: "Historical holdout predictions and walk-forward evaluation metrics." },
};

interface SidebarProps {
  page: PageId;
  onNavigate: (page: PageId) => void;
  health: Health | null;
  mobileOpen: boolean;
  onClose: () => void;
}

export function Sidebar({ page, onNavigate, health, mobileOpen, onClose }: SidebarProps) {
  return (
    <>
      {mobileOpen && <button className="mobile-backdrop" onClick={onClose} aria-label="Close navigation" />}
      <aside className={`sidebar ${mobileOpen ? "sidebar-open" : ""}`}>
        <div className="brand">
          <div className="brand-icon"><Snowflake size={22} strokeWidth={1.8} /></div>
          <div><strong>Cool<span>Sense</span></strong><small>DATA CENTER INTELLIGENCE</small></div>
          <button className="icon-button mobile-close" onClick={onClose} aria-label="Close menu"><X size={18} /></button>
        </div>
        <div className="workspace-label">WORKSPACE</div>
        <nav className="navigation" aria-label="Dashboard navigation">
          {navigation.map(({ id, label, icon: Icon, hint }) => (
            <button key={id} className={`nav-link ${page === id ? "nav-link-active" : ""}`}
              onClick={() => { onNavigate(id); onClose(); }} aria-current={page === id ? "page" : undefined}>
              <Icon size={18} strokeWidth={1.8} />
              <span>{label}<small>{hint}</small></span>
              {page === id && <span className="nav-active-mark" />}
            </button>
          ))}
        </nav>
        <div className="sidebar-bottom">
          <div className="backend-card">
            <div className={`backend-indicator ${health?.status === "ready" ? "indicator-ready" : health ? "indicator-degraded" : ""}`} />
            <div className="backend-copy"><span>Backend status</span><strong>{health?.status === "ready" ? "Systems ready" : health?.status === "degraded" ? "Degraded" : health ? "Connected" : "Checking…"}</strong></div>
            <CircleHelp size={15} className="text-muted" />
          </div>
          <div className="sidebar-footer"><Boxes size={14} /> Data Center Cooling <span>v1.0</span></div>
        </div>
      </aside>
    </>
  );
}

interface TopbarProps {
  page: PageId;
  timestamp?: string;
  refreshing: boolean;
  onRefresh: () => void;
  onMenu: () => void;
  onSignOut: () => void;
}

export function Topbar({ page, timestamp, refreshing, onRefresh, onMenu, onSignOut }: TopbarProps) {
  const pageMeta = titleByPage[page];
  return (
    <header className="topbar">
      <div className="topbar-title">
        <button className="icon-button menu-button" onClick={onMenu} aria-label="Open navigation"><Menu size={20} /></button>
        <div><div className="eyebrow"><span>COOLING INTELLIGENCE</span><ChevronDown size={12} /></div>
          <h1>{pageMeta.title}</h1><p>{pageMeta.subtitle}</p>
        </div>
      </div>
      <div className="topbar-actions">
        <div className="last-updated"><Clock3 size={15} /><span><small>LAST OBSERVATION</small><strong>{timestamp ? new Date(timestamp).toLocaleString() : "Not available"}</strong></span></div>
        <button className="button button-secondary refresh-button" onClick={onRefresh} disabled={refreshing}>
          <RefreshCw size={15} className={refreshing ? "spin" : ""} /> <span>{refreshing ? "Refreshing" : "Refresh"}</span>
        </button>
        <button className="icon-button signout-button" onClick={onSignOut} title="Sign out" aria-label="Sign out"><LogOut size={17} /></button>
      </div>
    </header>
  );
}

export function PageHeading({ eyebrow, title, action }: { eyebrow: string; title: string; action?: ReactNode }) {
  return <div className="section-heading"><div><div className="eyebrow">{eyebrow}</div><h2>{title}</h2></div>{action}</div>;
}

export function Panel({ title, description, children, className = "" }: {
  title: string; description?: string; children: ReactNode; className?: string;
}) {
  return <section className={`panel ${className}`}><div className="panel-heading"><div><h3>{title}</h3>{description && <p>{description}</p>}</div></div>{children}</section>;
}

export function MetricCard({ label, value, unit, icon, accent, detail }: {
  label: string; value: string; unit?: string; icon: ReactNode; accent: string; detail?: string;
}) {
  return <article className="metric-card"><div className={`metric-icon ${accent}`}>{icon}</div>
    <div className="metric-copy"><span>{label}</span><strong>{value}{unit && <small>{unit}</small>}</strong>{detail && <small className="metric-detail">{detail}</small>}</div>
  </article>;
}

export function StateMessage({ kind, title, detail, action }: {
  kind: "loading" | "error" | "empty"; title: string; detail?: string; action?: ReactNode;
}) {
  const Icon = kind === "loading" ? LoaderCircle : kind === "error" ? CircleHelp : Gauge;
  return <div className={`state-message state-${kind}`} role={kind === "error" ? "alert" : "status"}>
    <Icon size={20} className={kind === "loading" ? "spin" : ""} />
    <div><strong>{title}</strong>{detail && <p>{detail}</p>}{action}</div>
  </div>;
}

export function SectionTitle({ children }: { children: ReactNode }) {
  return <div className="subsection-title">{children}</div>;
}

export function TableEmpty({ children }: { children: ReactNode }) {
  return <div className="table-empty"><CircleHelp size={17} />{children}</div>;
}

export const DeltaIcon = ({ positive }: { positive: boolean }) =>
  positive ? <ArrowUpRight size={14} /> : <ArrowDownRight size={14} />;

export const ChartIcon = () => <Cpu size={15} />;
