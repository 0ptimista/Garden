```{=html}
<%
  const escapeHtml = (str) =>
    String(str || "")
      .replace(/&/g, "&amp;")
      .replace(/</g, "&lt;")
      .replace(/>/g, "&gt;")
      .replace(/"/g, "&quot;");

  const renderInlineMd = (raw) => {
    const escaped = escapeHtml(raw);
    return escaped
      .replace(/`([^`]+)`/g, "<code>$1</code>")
      .replace(/\[([^\]]+)\]\((https?:\/\/[^\s)]+|\/[^\s)]+)\)/g, (_m, text, url) => {
        if (/^https?:\/\//.test(url)) {
          return `<a href="${url}" target="_blank" rel="noopener noreferrer">${text}</a>`;
        }
        return `<a href="${url}" class="no-external">${text}</a>`;
      })
      .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
      .replace(/\*([^*]+)\*/g, "<em>$1</em>")
      .replace(/\r?\n/g, "<br>");
  };
%>
<div class="tags-directory" id="tags-directory">
  <div class="tags-unregistered-alert" id="tags-unregistered-alert" role="status" hidden></div>

  <div class="tags-grid">
    <% for (const item of items) { %>
      <article class="tag-card" id="tag-<%- item.id %>" data-tag-id="<%- item.id %>">
        <div class="tag-card-head">
          <h2 class="tag-card-name">
            <a class="no-external" href="/categories/<%- item.id %>.html">#<%- item.id %></a>
          </h2>
          <span class="tag-card-kind"><%- item.label %></span>
          <a class="tag-card-all no-external" href="/categories/<%- item.id %>.html">
            <span data-tag-count="<%- item.id %>">查看全部</span> →
          </a>
        </div>
        <p class="tag-card-desc"><%= renderInlineMd(item.description) %></p>
        <div class="tag-card-trail" data-tag-trail="<%- item.id %>"></div>
      </article>
    <% } %>
  </div>
</div>
```
