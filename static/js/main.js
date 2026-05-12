/* ── SmartComplaint AI – Main JS ─────────────────────────── */

document.addEventListener("DOMContentLoaded", () => {

  // ── Auto-dismiss alerts ──────────────────────────────────
  document.querySelectorAll(".alert.alert-dismissible").forEach(alert => {
    setTimeout(() => {
      try { bootstrap.Alert.getOrCreateInstance(alert).close(); } catch(e) {}
    }, 4000);
  });

  // ── Animate progress bars on load ───────────────────────
  const animateBars = () => {
    document.querySelectorAll(".progress-bar[data-width]").forEach(bar => {
      bar.style.width = bar.dataset.width + "%";
    });
    // Also animate bars that have inline width set to 0
    document.querySelectorAll(".progress-bar").forEach(bar => {
      if (bar.style.width && bar.style.width !== "0%") {
        const target = bar.style.width;
        bar.style.width = "0%";
        requestAnimationFrame(() => {
          setTimeout(() => { bar.style.width = target; }, 100);
        });
      }
    });
  };
  animateBars();

  // ── Scroll reveal animation ──────────────────────────────
  const observer = new IntersectionObserver((entries) => {
    entries.forEach(entry => {
      if (entry.isIntersecting) {
        entry.target.style.opacity = "1";
        entry.target.style.transform = "translateY(0)";
        observer.unobserve(entry.target);
      }
    });
  }, { threshold: 0.1 });

  document.querySelectorAll(".stat-card, .category-card, .how-card, .kpi-card, .chart-card, .admin-stat-card").forEach(el => {
    if (!el.style.opacity) {
      el.style.opacity = "0";
      el.style.transform = "translateY(20px)";
      el.style.transition = "opacity 0.5s ease, transform 0.5s ease";
    }
    observer.observe(el);
  });

  // ── Navbar scroll effect ─────────────────────────────────
  const navbar = document.querySelector(".navbar");
  if (navbar) {
    window.addEventListener("scroll", () => {
      if (window.scrollY > 20) {
        navbar.style.background = "rgba(30, 41, 59, 0.85)";
        navbar.style.backdropFilter = "blur(24px)";
      } else {
        navbar.style.background = "rgba(255, 255, 255, 0.1)";
        navbar.style.backdropFilter = "blur(20px)";
      }
    });
  }

  // ── Number counter animation for stat values ─────────────
  document.querySelectorAll(".stat-card h3, .kpi-value, .admin-stat-value").forEach(el => {
    const text = el.textContent.trim();
    const num = parseInt(text.replace(/\D/g, ""));
    if (!isNaN(num) && num > 0 && num < 10000) {
      let start = 0;
      const duration = 1200;
      const step = Math.ceil(num / (duration / 16));
      const timer = setInterval(() => {
        start = Math.min(start + step, num);
        el.textContent = text.replace(/\d+/, start);
        if (start >= num) clearInterval(timer);
      }, 16);
    }
  });

  // ── Tooltip init ─────────────────────────────────────────
  document.querySelectorAll('[title]').forEach(el => {
    new bootstrap.Tooltip(el, { trigger: "hover" });
  });

  // ── Table row click to view ──────────────────────────────
  document.querySelectorAll(".admin-table tbody tr").forEach(row => {
    row.style.cursor = "pointer";
    row.addEventListener("click", (e) => {
      if (e.target.closest("form") || e.target.closest(".action-btn")) return;
      const viewBtn = row.querySelector(".action-view");
      if (viewBtn) window.location.href = viewBtn.href;
    });
  });

});
