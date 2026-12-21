import { useState } from 'react';
import { NavLink, Outlet } from 'react-router-dom';
import { Activity, BookOpenCheck, ChevronRight, Compass, GraduationCap, Menu, X, UsersRound, Layers3, History, BarChart3, Settings } from 'lucide-react';

const navigation = [
  { to: '/', label: 'Overview', icon: Compass, end: true },
  { to: '/assessment/new', label: 'New assessment', icon: Activity },
  { to: '/predict/admission', label: 'Admission prediction', icon: Activity },
  { to: '/predict/first-semester', label: 'First-semester prediction', icon: GraduationCap },
  { to: '/students', label: 'Students', icon: UsersRound },
  { to: '/batch', label: 'Batch prediction', icon: Layers3 },
  { to: '/cohorts', label: 'Cohorts', icon: UsersRound },
  { to: '/history', label: 'Assessment history', icon: History },
  { to: '/analytics', label: 'Analytics', icon: BarChart3 },
  { to: '/models', label: 'Model performance', icon: Activity },
  { to: '/settings', label: 'Settings', icon: Settings },
  { to: '/about', label: 'Methodology', icon: BookOpenCheck },
];

function Brand() {
  return (
    <div className="brand-lockup">
      <div className="brand-mark" aria-hidden="true"><span /><span /><span /><i /></div>
      <div>
        <div className="brand-title">Student Academic</div>
        <div className="brand-subtitle">INTELLIGENCE</div>
      </div>
    </div>
  );
}

function NavigationLinks({ onNavigate, guestMode = false }) {
  const visibleNavigation = guestMode ? navigation.filter(({ to }) => ['/predict/admission', '/predict/first-semester', '/about'].includes(to)) : navigation;
  return visibleNavigation.map(({ to, label, icon: Icon, end }) => (
    <NavLink
      key={to}
      to={to}
      end={end}
      onClick={onNavigate}
      className={({ isActive }) => `nav-link ${isActive ? 'nav-link-active' : ''}`}
    >
      <Icon size={18} strokeWidth={1.8} aria-hidden="true" />
      <span>{label}</span>
      <ChevronRight className="nav-chevron" size={15} aria-hidden="true" />
    </NavLink>
  ));
}

export default function AppShell({ apiState, outletContext, onLogout }) {
  const [mobileOpen, setMobileOpen] = useState(false);
  const guestMode = outletContext.user?.role === 'guest';
  const connection = apiState === 'online' ? 'Connected' : apiState === 'loading' ? 'Checking API' : 'API unavailable';

  return (
    <div className="app-frame min-h-screen bg-paper">
      <aside className="desktop-sidebar" aria-label="Primary navigation">
        <Brand />
        <div className="sidebar-section-label">{guestMode ? 'TEACHER GUEST DEMO' : 'WORKSPACE'}</div>
        <nav className="sidebar-nav"><NavigationLinks guestMode={guestMode} /></nav>
        <div className="sidebar-bottom">
          <div className={`connection-card connection-${apiState}`}>
            <span className="status-dot" aria-hidden="true" />
            <div><span className="connection-label">Research API</span><span className="connection-value">{connection}</span></div>
          </div>
          <div className="sidebar-disclaimer">Research interface<br />Human review required</div>
        {outletContext.user && <button className="secondary-button logout-button" onClick={onLogout}>{guestMode ? 'Exit guest mode' : `Sign out · ${outletContext.user.username}`}</button>}
        </div>
      </aside>

      <div className="mobile-header">
        <Brand />
        <button className="icon-button" type="button" aria-label={mobileOpen ? 'Close navigation' : 'Open navigation'} aria-expanded={mobileOpen} onClick={() => setMobileOpen((value) => !value)}>
          {mobileOpen ? <X size={21} /> : <Menu size={21} />}
        </button>
      </div>
      {mobileOpen && <button className="mobile-scrim" aria-label="Close navigation" onClick={() => setMobileOpen(false)} />}
      <nav className={`mobile-drawer ${mobileOpen ? 'mobile-drawer-open' : ''}`} aria-label="Mobile navigation" aria-hidden={!mobileOpen}>
        <div className="mobile-drawer-head"><Brand /><button className="icon-button" type="button" aria-label="Close navigation" onClick={() => setMobileOpen(false)}><X size={20} /></button></div>
        <NavigationLinks guestMode={guestMode} onNavigate={() => setMobileOpen(false)} />
        {outletContext.user && <button className="secondary-button logout-button" onClick={onLogout}>{guestMode ? 'Exit guest mode' : `Sign out · ${outletContext.user.username}`}</button>}
        <div className={`connection-card connection-${apiState}`}><span className="status-dot" aria-hidden="true" /><div><span className="connection-label">Research API</span><span className="connection-value">{connection}</span></div></div>
      </nav>

      <main id="main-content" className="main-panel">
        <Outlet context={outletContext} />
      </main>
    </div>
  );
}
