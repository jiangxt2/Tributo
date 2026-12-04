(() => {
  const pages = new Map();
  const positions = new Map();
  let activeUrl = new URL(location.href);
  let operationId = 0;
  let switching = false;
  let sectionLinks = [];
  let sectionFrame = 0;

  function updateVersions() {
    const versions = window.tributoVersionData?.versions;
    const selected = versions?.current?.slug;
    const entries = versions?.active?.filter(item =>
      (item.slug === "latest" || /^releases-\d+\.\d+\.\d+$/.test(item.slug))
      && item.urls?.documentation?.startsWith("https://tributo.readthedocs.io/")
    );
    if (!entries?.length || !entries.some(item => item.slug === selected)) return;
    const menus = document.querySelectorAll(".tributo-version-switch");
    if (!menus.length) return;
    for (const menu of menus) {
      menu.replaceChildren(...entries.map(item => {
        const option = document.createElement("option");
        option.value = item.urls.documentation;
        option.textContent = item.slug === "latest"
          ? (isChinese() ? "开发版" : "Development")
          : item.slug.replace(/^releases-/, "");
        option.selected = item.slug === selected;
        return option;
      }));
    }
    document.documentElement.classList.add("tributo-versions-ready");
  }

  document.addEventListener("tributo-versions-ready", updateVersions);
  document.addEventListener("change", event => {
    if (event.target.matches(".tributo-version-switch")) location.assign(event.target.value);
  });

  const status = document.createElement("div");
  status.className = "tributo-language-status visually-hidden";
  status.setAttribute("role", "status");
  status.setAttribute("aria-live", "polite");

  function isChinese() {
    return document.documentElement.lang.startsWith("zh");
  }

  function updateSidebarButton() {
    const button = document.getElementById("pst-collapse-sidebar-button");
    if (!button) return;
    const collapsed = document.documentElement.classList.contains("tributo-sidebar-collapsed");
    const label = isChinese()
      ? (collapsed ? "展开目录" : "收起目录")
      : (collapsed ? "Expand navigation" : "Collapse navigation");
    button.setAttribute("aria-expanded", String(!collapsed));
    button.setAttribute("aria-label", label);
    button.title = label;
    button.querySelector(".tributo-sidebar-icon").textContent = collapsed ? "›" : "‹";
  }

  function highlightSection() {
    sectionFrame = 0;
    let current = sectionLinks[0];
    for (const entry of sectionLinks) {
      if (entry.section.getBoundingClientRect().top <= 130) current = entry;
    }
    for (const entry of sectionLinks) {
      const active = entry === current;
      entry.link.classList.toggle("active", active);
      if (active) entry.link.setAttribute("aria-current", "location");
      else entry.link.removeAttribute("aria-current");
    }
  }

  function scheduleSectionHighlight() {
    if (!sectionFrame) sectionFrame = requestAnimationFrame(highlightSection);
  }

  function updateSectionNavigation() {
    sectionLinks = [...document.querySelectorAll(".tributo-page-sections a[href]")].flatMap(link => {
      const id = decodeURIComponent(new URL(link.href).hash.slice(1));
      const section = id && document.getElementById(id);
      return section ? [{ link, section }] : [];
    });
    scheduleSectionHighlight();
  }

  async function fetchText(url) {
    const controller = new AbortController();
    const timeout = setTimeout(() => controller.abort(), 10000);
    try {
      const response = await fetch(url, { signal: controller.signal });
      if (!response.ok) throw new Error(`HTTP ${response.status}`);
      return await response.text();
    } finally {
      clearTimeout(timeout);
    }
  }

  function wrappedJson(text, prefix) {
    if (!text.startsWith(prefix)) throw new Error("Invalid language data");
    return JSON.parse(text.slice(prefix.length, text.lastIndexOf(")")));
  }

  function loadPage(url) {
    const key = url.origin + url.pathname;
    if (!pages.has(key)) {
      const pending = fetchText(url).then(html => {
        const doc = new DOMParser().parseFromString(html, "text/html");
        if (!doc.querySelector(".bd-article-container") || !doc.querySelector(".bd-docs-nav")) {
          throw new Error("Incomplete translated page");
        }
        return html;
      }).catch(error => {
        pages.delete(key);
        throw error;
      });
      pages.set(key, pending);
    }
    return pages.get(key);
  }

  async function prepareSearch(doc, url) {
    const root = new URL(doc.documentElement.dataset.content_root, url);
    const translationScript = doc.querySelector('script[src*="/translations.js"], script[src^="_static/translations.js"]');
    const translations = translationScript
      ? fetchText(new URL(translationScript.getAttribute("src"), url))
        .then(text => wrappedJson(text, "Documentation.addTranslations("))
      : null;
    const index = typeof Search === "undefined"
      ? null
      : fetchText(new URL("searchindex.js", root))
        .then(text => wrappedJson(text, "Search.setIndex("));
    const [languageMessages, searchIndex] = await Promise.all([translations, index]);
    return { languageMessages, searchIndex, root };
  }

  function loadSearchLanguage(root) {
    if (typeof Search === "undefined") return Promise.resolve();
    return new Promise((resolve, reject) => {
      const script = document.createElement("script");
      const timeout = setTimeout(() => {
        script.remove();
        reject(new Error("Search language timed out"));
      }, 10000);
      script.src = new URL("_static/language_data.js", root).href;
      script.onload = () => {
        clearTimeout(timeout);
        script.remove();
        resolve();
      };
      script.onerror = () => {
        clearTimeout(timeout);
        script.remove();
        reject(new Error("Search language unavailable"));
      };
      document.head.append(script);
    });
  }

  async function waitForSearch() {
    if (typeof Search === "undefined") return;
    const summary = document.querySelector("#search-results .search-summary");
    const deadline = Date.now() + 10000;
    while (summary && !summary.textContent.trim()) {
      if (Date.now() >= deadline) throw new Error("Search is still running");
      await new Promise(resolve => setTimeout(resolve, 50));
    }
  }

  function readingPosition() {
    const headings = [...document.querySelectorAll("article :is(h1, h2, h3, h4, h5, h6)")];
    const visibleHeading = headings.find(node => {
      const bounds = node.getBoundingClientRect();
      return bounds.bottom >= 110 && bounds.top < innerHeight;
    });
    const heading = visibleHeading
      || headings.filter(node => node.getBoundingClientRect().top <= 110).at(-1);
    return {
      id: heading?.parentElement.id,
      offset: heading?.getBoundingClientRect().top,
      scrollY,
    };
  }

  function replaceRegion(doc, selector) {
    const current = document.querySelector(selector);
    const translated = doc.querySelector(selector);
    if (current && translated) current.replaceChildren(...translated.childNodes);
  }

  function updateElements(doc, selector, attributes) {
    const translated = [...doc.querySelectorAll(selector)];
    document.querySelectorAll(selector).forEach((current, index) => {
      const target = translated[index];
      if (!target) return;
      for (const name of attributes) {
        if (target.hasAttribute(name)) current.setAttribute(name, target.getAttribute(name));
      }
    });
  }

  function reportFailure(url) {
    status.classList.remove("visually-hidden");
    status.textContent = isChinese() ? "语言切换失败。 " : "Language switching failed. ";
    const fallback = document.createElement("a");
    fallback.href = url;
    fallback.textContent = isChinese() ? "打开对应页面" : "Open the translated page";
    status.append(fallback);
  }

  async function switchLanguage(url, pushHistory, savedPosition) {
    const operation = ++operationId;
    switching = true;
    status.classList.add("visually-hidden");
    status.textContent = isChinese() ? "正在切换语言" : "Switching language";
    document.querySelectorAll(".tributo-language-switch").forEach(link => link.setAttribute("aria-busy", "true"));
    try {
      const html = await loadPage(url);
      const doc = new DOMParser().parseFromString(html, "text/html");
      const data = await prepareSearch(doc, url);
      await waitForSearch();
      if (operation !== operationId) return;
      await loadSearchLanguage(data.root);
      if (operation !== operationId) return;
      const position = savedPosition || readingPosition();
      positions.set(activeUrl.origin + activeUrl.pathname + activeUrl.search, readingPosition());
      const sidebar = document.querySelector("dialog[open].bd-sidebar-primary")
        || document.getElementById("pst-primary-sidebar");
      const sidebarScroll = sidebar?.scrollTop || 0;
      const codeBlocks = [...document.querySelectorAll(".bd-article div.highlight")];
      doc.querySelectorAll(".bd-article div.highlight").forEach((block, index) => {
        if (codeBlocks[index]?.textContent === block.textContent) block.replaceWith(codeBlocks[index]);
      });
      if (pushHistory) {
        history.replaceState({ ...history.state, tributoLocale: true, tributoPosition: position }, "", location.href);
        history.pushState({ tributoLocale: true, tributoPosition: position }, "", url);
      }
      document.title = doc.title;
      document.documentElement.lang = doc.documentElement.lang;
      document.documentElement.dataset.content_root = doc.documentElement.dataset.content_root;
      replaceRegion(doc, ".bd-article-container");
      replaceRegion(doc, ".bd-docs-nav");
      updateElements(doc, ".bd-docs-nav", ["aria-label"]);
      replaceRegion(doc, ".bd-footer");
      document.querySelectorAll(".tributo-language-switch").forEach((link, index) => {
        const translated = doc.querySelectorAll(".tributo-language-switch")[index];
        if (translated) link.textContent = translated.textContent;
      });
      updateElements(doc, ".tributo-language-switch", ["href", "lang", "hreflang"]);
      updateElements(doc, ".tributo-version-switch", ["aria-label"]);
      document.querySelectorAll('.tributo-version-switch option[value$="/en/latest/"]').forEach(option => {
        option.textContent = isChinese() ? "开发版" : "Development";
      });
      updateVersions();
      updateElements(doc, ".navbar-brand", ["href", "title"]);
      updateElements(doc, ".navbar-brand img", ["src", "alt"]);
      updateElements(doc, "form.bd-search", ["action"]);
      updateElements(doc, 'input[name="q"]', ["placeholder", "aria-label"]);
      updateElements(doc, ".search-button__button, .primary-toggle, .theme-switch-button", ["title", "aria-label"]);
      updateElements(doc, 'link[rel="canonical"]', ["href"]);
      replaceRegion(doc, "#pst-back-to-top");
      replaceRegion(doc, "#pst-skip-link");
      const languageMeta = document.querySelector('meta[name="docsearch:language"]');
      if (languageMeta) languageMeta.content = doc.documentElement.lang;
      DOCUMENTATION_OPTIONS.LANGUAGE = doc.documentElement.lang;
      if (typeof Documentation !== "undefined") {
        Documentation.TRANSLATIONS = data.languageMessages?.messages || {};
        Documentation.LOCALE = data.languageMessages?.locale || "en";
        Documentation.PLURAL_EXPR = isChinese() ? () => 0 : n => (n === 1 ? 0 : 1);
      }
      if (typeof Search !== "undefined") {
        Search.setIndex(data.searchIndex);
        const output = document.getElementById("search-results");
        const query = url.searchParams.get("q");
        if (output) {
          output.replaceChildren();
          if (query) Search.performSearch(query);
        }
      }
      updateSidebarButton();
      updateSectionNavigation();
      if (sidebar) sidebar.scrollTop = sidebarScroll;
      const section = position.id ? document.getElementById(position.id) : null;
      const heading = section?.querySelector(":scope > :is(h1, h2, h3, h4, h5, h6)") || section;
      scrollTo({
        left: 0,
        top: heading ? heading.getBoundingClientRect().top + scrollY - position.offset : position.scrollY,
        behavior: "instant",
      });
      activeUrl = new URL(url);
      status.textContent = isChinese() ? "已切换为简体中文" : "Switched to English";
    } catch (error) {
      if (operation !== operationId) return;
      if (!pushHistory) history.replaceState({ ...history.state, tributoLocale: true }, "", activeUrl);
      reportFailure(url);
    } finally {
      if (operation === operationId) {
        switching = false;
        document.querySelectorAll(".tributo-language-switch").forEach(link => link.removeAttribute("aria-busy"));
      }
    }
  }

  document.addEventListener("click", event => {
    if (event.button !== 0 || event.ctrlKey || event.metaKey || event.shiftKey || event.altKey) return;
    const link = event.target.closest(".tributo-language-switch");
    if (!link) {
      const navigation = event.target.closest(".bd-docs-nav a[href]");
      navigation?.closest("dialog[open]")?.close();
      return;
    }
    const url = new URL(link.href);
    if (url.origin !== location.origin) return;
    event.preventDefault();
    if (switching) return;
    url.search = location.search;
    url.hash = location.hash;
    switchLanguage(url, true);
  });

  window.addEventListener("popstate", event => {
    if (location.pathname !== activeUrl.pathname || switching) {
      const url = new URL(location.href);
      const position = positions.get(url.origin + url.pathname + url.search)
        || event.state?.tributoPosition;
      switchLanguage(url, false, position);
    }
  });
  window.addEventListener("scroll", scheduleSectionHighlight, { passive: true });
  window.addEventListener("hashchange", scheduleSectionHighlight);
  window.addEventListener("resize", scheduleSectionHighlight);

  function initialize() {
    updateVersions();
    document.body.append(status);
    history.replaceState({ ...history.state, tributoLocale: true }, "", location.href);
    const button = document.getElementById("pst-collapse-sidebar-button");
    if (button) {
      button.closest(".sidebar-primary-item")?.classList.add("tributo-sidebar-toggle-item");
      document.documentElement.classList.toggle(
        "tributo-sidebar-collapsed",
        localStorage.getItem("tributo-sidebar-collapsed") === "true"
      );
      button.addEventListener("click", () => {
        const collapsed = document.documentElement.classList.toggle("tributo-sidebar-collapsed");
        localStorage.setItem("tributo-sidebar-collapsed", String(collapsed));
        updateSidebarButton();
      });
      updateSidebarButton();
    }
    updateSectionNavigation();
  }
  if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", initialize);
  else initialize();
})();
