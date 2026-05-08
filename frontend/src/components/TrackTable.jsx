export default function TrackTable({ tracks }) {
  if (!tracks.length) return <div className="empty">No active tracks</div>;

  return (
    <div className="track-table-wrap">
      <table className="track-table">
        <thead>
          <tr>
            <th>ID</th>
            <th>Class</th>
            <th>Conf</th>
            <th>Center X</th>
            <th>Center Y</th>
            <th>Depth (m)</th>
            <th>Age</th>
            <th>State</th>
          </tr>
        </thead>
        <tbody>
          {tracks.map((t) => (
            <tr key={t.track_id} className={t.state === "lost" ? "row-lost" : ""}>
              <td><span className="track-id">#{t.track_id}</span></td>
              <td>{t.class_name}</td>
              <td>{(t.confidence * 100).toFixed(1)}%</td>
              <td>{t.center?.[0]?.toFixed(0) ?? "—"}</td>
              <td>{t.center?.[1]?.toFixed(0) ?? "—"}</td>
              <td>{t.pos3d ? t.pos3d.z.toFixed(2) : "—"}</td>
              <td>{t.age}</td>
              <td><span className={`badge badge-${t.state}`}>{t.state}</span></td>
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}
