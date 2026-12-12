// Lets the map buttons reach the map that is on screen, without React passing it around.
export interface MapActions {
  zoom: (factor: number) => void
  whole: () => void
}

let shown: MapActions | null = null

export const mapActions: MapActions = {
  zoom: (factor) => shown?.zoom(factor),
  whole: () => shown?.whole(),
}

/** Called by the map when it starts. Returns the function that lets go again. */
export function offerActions(actions: MapActions): () => void {
  shown = actions
  return () => {
    if (shown === actions) shown = null
  }
}
