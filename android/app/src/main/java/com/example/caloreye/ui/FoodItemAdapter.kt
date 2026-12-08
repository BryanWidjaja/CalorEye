package com.example.caloreye.ui

import android.view.LayoutInflater
import android.view.View
import android.view.ViewGroup
import android.widget.TextView
import androidx.recyclerview.widget.RecyclerView
import com.example.caloreye.R

class FoodItemAdapter : RecyclerView.Adapter<FoodItemAdapter.ItemViewHolder>() {
    private val rows = mutableListOf<Pair<String, String>>()

    fun submitList(newRows: List<Pair<String, String>>) {
        rows.clear()
        rows.addAll(newRows)
        notifyDataSetChanged()
    }

    override fun onCreateViewHolder(parent: ViewGroup, viewType: Int): ItemViewHolder {
        val view = LayoutInflater.from(parent.context).inflate(R.layout.item_food_row, parent, false)

        return ItemViewHolder(view)
    }

    override fun onBindViewHolder(holder: ItemViewHolder, position: Int) {
        val row = rows[position]
        holder.bind(row.first, row.second)
    }

    override fun getItemCount(): Int {
        return rows.size
    }

    class ItemViewHolder(itemView: View) : RecyclerView.ViewHolder(itemView) {
        private val titleText: TextView = itemView.findViewById(R.id.itemTitle)
        private val valueText: TextView = itemView.findViewById(R.id.itemValue)

        fun bind(label: String, value: String) {
            titleText.text = label
            valueText.text = value
        }
    }
}
